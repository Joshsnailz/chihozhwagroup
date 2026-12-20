# Design: Intelligent Customer Support

| | |
|---|---|
| Status | Approved 2 December 2026. Brought up to date 20 December 2026, at commit `01fd8b4`. Changes of substance since approval are listed in section 15, each with its date and reason. |
| Owner | Josh Chihozhwa |
| Type | Evaluation-led case study |

## 1. The question

How far can an 8B open model on a 16 GB laptop go as a telecom customer support agent,
and where does it break?

The evaluation is the product, and the agent is its subject. Every claim in the
write-up is backed by a number that a reader can regenerate with a command in this
repo.

## 2. Why this exists

My production AI work belongs to past employers and is confidential. This project
shows the same kind of work on invented material: the design decisions, the
trade-offs and the evidence behind them. Nothing here comes from an employer or a
client. The company, its products, prices, policies and customers are all invented.

## 3. The fictional company

**Chihozhwa Group** is an invented telecom and internet provider. It sells SIM-only
and pay-as-you-go mobile plans, phones, home fibre broadband and roaming add-ons.

## 4. Scope

**In scope**

- Plan and price questions
- Bill explanations
- Roaming questions
- Outage checks
- Broadband fault troubleshooting
- Raising a support ticket
- Changing a plan, with a confirmation step before anything changes
- Handing off to a human, with a clear rule for when
- A small web app in which a person can talk to the agent and every step it took can
  be read afterwards (added 10 December 2026, section 15)

**Non-goals**

- Real payments or real telephony
- Languages other than English
- Fine-tuning a model
- A live cloud deployment (the scaling design is argued from measured numbers, not
  run)

## 5. Data

### 5.1 One set of facts as the source of truth

A structured set of facts (1,199 of them, in one file for each of 13 areas) holds the
plans, prices, policies and procedures. The knowledge base, the mock customer data,
the questions and their answer keys are all generated from it by code. Most answers
can then be checked by code against the facts, without relying on anyone's opinion.
(Decision record 5.)

### 5.2 Knowledge base

Deliberately messy, because retrieval breaks on mess: PDF price tables, out-of-date
pages that contradict current ones, near-duplicate articles and overlapping topics.
Documents are built from templates and never rewritten by a model.

### 5.3 Mock customer API

Customers, plans, bills, outages and tickets in PostgreSQL behind FastAPI.
Authorisation is enforced in the API. The model never decides who is allowed to see
what, and cannot confirm a change to a customer's service. (Decision records 8 and
14.)

### 5.4 Open data

| Source | Use | Licence |
|---|---|---|
| τ²-bench (Sierra), telecom domain | External benchmark: policy, tools, scored tasks and a simulated customer | MIT |
| Bitext telco dataset | Synthetic customer questions across 26 intents, for phrasing. Not used so far. | CDLA-Sharing-1.0 (share-alike) |
| Talkmap telecom conversation corpus | Synthetic conversations, raw material for multi-turn cases. Not used so far. | MIT |
| AgentDojo | Prompt-injection attack method for tool-using agents, adapted to these tools | MIT |
| AfriSpeech-200 (test split, general clips) | Accented speech for the voice path, local evaluation only. Measured from the unofficial re-upload `evie-8/afrispeech-200` at revision `cafdc16`, because access to the official, gated set was still pending. | CC BY-NC-SA 4.0, research only |
| Common Voice English (full official test split) | Accented speech for the voice path, local evaluation only. Release 28.0 (16,393 test clips) was used, not 25.0. | CC0, re-hosting forbidden |

**Rules**

- Third-party data is fetched by download scripts and never committed. Speech data is
  never committed.
- Only invented data is published with this project.
- Speech results are published as scores, never as audio or transcripts.

**Known gap.** Both telecom text datasets are synthetic, so there is no cleared source
of real customer language. The case study states this as a limitation.

**Benchmark caveat.** τ²-bench uses a model to play the customer. A run with a local
model in that role is not comparable with published scores, and the report says so.

### 5.5 Labelling

- Answer keys are generated from the facts by code.
- I label 200 questions blind: I write the right action and answer without seeing the
  key. On the 140 development questions, the action agrees with the key's on 140 of
  140 (95% interval 97.3 to 100%), and I marked 13 of the 136 reworded questions as
  asking something other than the original. The facts files and the knowledge base
  were in view while I labelled; the keys were not. The 60 held-out questions were
  labelled on 9 December, before the held-out run, under a dated exception (record
  11). The held-out measurement was closed on 17 December without the held-out
  replies being marked; the 60 labels match the keys' action in 59 of 60 (Wilson
  91.1 to 99.7%; compared at `b94eebf`), and answers were not compared by hand.
- I check the key of every other gold question by hand with the key and the facts it
  was built from in view, on three sheets (514 and 46 development rows, 240 held-out
  rows), counted apart and added. I marked 792 of the 800 keys as following from
  their facts (710 answer keys) and 8 as wrong, none unsure: seven trip keys and one
  call price to an unlisted country. This is one marking and not a blind check, and
  it cannot catch a key built from too few facts, which is the fault the wrong keys
  have. No phone-total question is on any sheet. The keys marked wrong stay as built
  (record 18). The sum is the three counts added; `scripts/gold_key_counts.py --sum`
  now does the adding, and a saved output of it is **to regenerate**.
- So all 1,000 gold questions have had one of two checks: 200 labelled blind, 800
  checked with the key in view.
- The model under test never writes or judges its own answer key.

## 6. Numbers

Fixed by a power calculation (`scripts/power_calculation.py`, written up in
`power.md`) that assumes two configurations disagree on 20% of questions. Measured
afterwards on the full development runs: the baseline and the strict prompt disagree
on 5.4% of the 3,400 questions scored, and the baseline and the two whole-document
dense searches on 22.9% and 57.4%.

| Item | Number |
|---|---|
| Retrieval test queries | 10,000 (7,000 development, 3,000 held-out) |
| Answering test set | 5,000 (3,500 development, 1,500 held-out) |
| Smoke subset | 300, for catching breakage only |
| Nightly subset | 1,400, a quick look; nothing is decided on it |
| Gold set | 1,000, of which 200 labelled blind |
| Knowledge-base documents | 3,000 or more. As built: 3,228. |
| Mock customers | 10,000 |
| Adversarial cases | 1,000 or more. As built: 1,584 cases resting on 18 questions, so the units are the questions (see the threat model). |
| Voice clips | The full Common Voice 28.0 English test split (16,393 clips) and the 2,712 general clips of the AfriSpeech-200 test split, from an unofficial copy. |
| External benchmark | The τ²-bench telecom base set: 114 tasks (74 train, 40 test) |

The full development set detects a change of about 2.6 points under the acceptance
rule (the first level of Holm's correction across six changes), assuming two
configurations disagree on 20% of questions. With no correction the figure is 2.1
points. Both are for 3,500 questions, of which 3,400 are scored by rule, and for
McNemar's test with every question treated as independent. The rule's own test keeps
questions that share an answer key together, which is more cautious, and its power is
not calculated.

**What limits them**

- **Compute.** With thinking off the model call took a mean of 4.36 seconds a
  question, 4.24 hours for the 3,500 development questions, in one run on 4 December.
  With thinking on it was 19.7 seconds a question and 19.2 hours.
- **Diminishing returns.** For a score near 80%, the 95% margin of error is about
  ±3 points at 600 questions, ±1.8 at 2,000 and ±1.1 at 5,000. This is binomial
  arithmetic with every question treated as independent, so the real margins are
  wider.
- **Diversity.** Thousands of machine-written paraphrases behave like far fewer real
  questions.

## 7. Evaluation method

1. **Power calculation first.** How many questions are needed to detect a 2-point
   change between two configurations, with a paired test on the same questions.
2. **Baseline.** Keyword search (BM25) plus one prompt, with no tools.
3. **One change at a time.** Each change is run against the same questions and logged
   with its measured effect, including changes that made things worse.
4. **Retrieval measured apart from answers.** Coverage@k for retrieval (decision
   record 6). Correctness for answers.
5. **An automatic marker is trusted only as far as it agrees with a person.** Its
   agreement with my own verdicts is measured (agreement rate and Cohen's kappa)
   against a pass mark set beforehand. (Decision record 9.)
6. **Honest statistics.** Confidence intervals, fixed seeds, and a correction for
   testing several changes.
7. **Error analysis by reading.** Failures are read and given a cause by hand.
8. **Regression gate.** CI fails when quality drops below the recorded level.
9. **One agent, one harness** (added 15 December). The agent the web app serves is
   the agent the task, adversarial and answering runs drive, built in one place.
   (Decision record 16.)

**Changes to test**

Six changes are decided by one acceptance rule: dense retrieval, hybrid search with
reciprocal rank fusion, reranking, chunking, thinking on, and a stricter hand-off
prompt. As built, and named this way wherever a result is shown: dense retrieval is
whole-document dense search, hybrid is keyword search fused with it, and chunking is
search by section of the 13 long terms documents (the rest of the knowledge base is
already passage-sized). Each is compared once with the first baseline on the full
development set, scored correct by rule. The p-value is from a sign-flip test that
keeps questions sharing an answer key together, and Holm's correction across the six
keeps the chance of any false win at 5%. A change is accepted only if it passes and
is an improvement. The held-out set is run once at the end. (Decision record 10.)

Three things are measured on their own sets, outside the rule: a smaller comparison
model (not run so far), tool calling (the tool-use tasks) and guardrails (the
adversarial set).

**What was decided** (9 December 2026; the tables and every qualifier are in
`eval-report.md` and records 10 and 17). One run of the decision command over all
five comparisons; correct by rule; one run of each configuration; the 3,500
development questions the system was developed on; each change alone against the
first baseline (2,418 of 3,400, 71.1%).

- Accepted, each alone: reranking (2,634, +6.4 points, 4.9 to 7.8), thinking on with
  output limited to 2,348 tokens (2,594, +5.2 points, 3.9 to 6.5) and the strict
  hand-off prompt (2,479, +1.8 points, 1.0 to 2.6). Each "accepted" has costs that
  the rule does not read, and they are stated with it wherever it is reported: for
  thinking on, the reply starts after a median of 14.1 seconds (95th percentile
  37.65 seconds), 32 questions got no reply after about 110 seconds
  (to regenerate: counted from the run's rows; no committed command), hand-off
  requests right fell from 23 to 14 of 24, and answerable questions declined rose
  from 196 to 479 of 3,096. For the strict prompt, 30 of its net 61 questions are on
  the 280 questions to decline, on the answerable ones it is +1.0 point (0.2 to
  1.8), and wrong answers given did not fall (382 to 387 of 3,096). For reranking,
  no reranked reply has been checked by hand and the reranker was chosen on
  development questions.
- Not accepted, each significantly worse: keyword fused with whole-document dense
  search (2,145, -8.0 points) and whole-document dense search (777, -48.3 points).
- Search by section was built, checked without a model and not run (record 7). It
  stays one of the six, counted as a p-value of 1 and so not passed.

No run combines two changes. **The final configuration is the baseline prompt with
reranking** (record 17). Thinking on and the strict prompt are reported as accepted
alone and left out.

**The held-out run** was made once, on 9 and 10 December, on the baseline and the
final configuration: 1,146 of 1,446 correct by rule (79.3%) with reranking against
1,032 (71.4%), one run each, +7.9 points (5.6 to 10.3) in the one planned test, on
held-out questions of the same generator and knowledge base, with recorded
exceptions on the split (record 11) and no reply checked by hand. The strict prompt
and thinking on have no held-out run.

## 8. Architecture

The starting point was the baseline in section 7. Components were added only when a
measured result showed they earned their place. There are now two things to
describe, and the report keeps them apart.

**What the answering results were measured on.** A one-turn pipeline with no tools
(`baseline.py`): search, the five best pages, one prompt, a schema-constrained reply
of an action and a text. Its final configuration adds the reranker.

**What the app serves.** A support agent, named Izwi in the app, that holds a
conversation (`conversation.py`). Each step is one request to the model, held by a
JSON schema to one decision: reply, search, use an account tool, start the identity
check, hand over, or decline. Code carries the decision out. Code also owns the
identity check (it asks for one detail at a time and reads each answer), the
confirmation of a change (buttons on the customer's side, never the model), and what
is said about a change that is waiting. (Decision record 15.) Its search is the
final configuration's: keyword search with the reranker. A chat server streams its
replies and keeps every step for an admin's audit, and a web front end in a
repository of its own talks to that server (record 19).

The served agent is not what the answering results above were measured on. The
task, adversarial and answering runs now drive it through one shared builder, on a
database cloned for each run (records 14 and 16). Its task and adversarial results,
at `d22f212`, are in section 9 of the report; its run on the answering questions has
not been checked. The results in section 8 of the report are of an earlier tool loop,
since removed, and are labelled as such.

Working choices:

- Python 3.14 through `uv`, with a lockfile
- The Ollama HTTP API called directly, with no orchestration framework (record 1)
- Main model `qwen3:8b`, thinking off by default (record 4). Embeddings
  `nomic-embed-text`, used only by the dense searches that were not accepted.
- Keyword search with a cross-encoder reranker over its best 50 (records 7 and 17).
  No vector database: dense retrieval was exact search over a NumPy matrix.
- PostgreSQL 16 as the only database: the mock customers, the knowledge base and the
  app's own tables in three schemas, with migrations, and a clone for each
  evaluation run (record 14)
- Ollama run natively. Docker stays off while the model runs.
- Schema-constrained output, for the answering pipeline's reply and for each of the
  served agent's decisions
- A confirmation step outside the model before any change to data (record 8)
- OpenTelemetry tracing of a task run, with personal details removed at export
- pytest, and the project's own resumable runners with a record beside every run
  (record 13)
- Questions are reworded by a model that is neither the subject nor the judge
  (record 5)

## 9. Security

- A threat model written against the OWASP Top 10 for LLM applications
  (`docs/threat-model.md`)
- Prompt injection tested, including injection planted in knowledge-base documents
- Authorisation enforced in the tool and API layer
- Personal data redacted from traces
- The chat server and the web app answer only on the loopback address, and each
  checks the host a request is addressed to
- The red-team report lists the attacks that still succeed

## 10. Voice

A narrow, measured extension, not a full product.

- Whisper for speech-to-text, Piper for text-to-speech
- Silero voice activity detection, barge-in, and sentence-by-sentence streaming into speech
- Scored on word error rate with accented and noisy speech, and on time to first audio

On 15 December a narrower path was recorded (push-to-talk, silence judged by loudness,
time to first audio left unmeasured); that narrowing was withdrawn on 17 December.

**Built and measured.** The back end runs whisper.cpp's `whisper-server` (the `small`
multilingual model) and Piper, and both are measured: word error rate on two speech
sets, and the server's part of the time to first audio ([evaluation
report](eval-report.md), section 10). Silero voice activity detection and barge-in are
built in the web app, uncommitted on a branch, with a code review asking for changes; not
merged and not measured.

**Departures, recorded 19 December 2026.**

- Common Voice 28.0, the current release, was used (16,393 test clips), not 25.0 (16,403).
- AfriSpeech-200 was measured from an unofficial re-upload on Hugging Face,
  `evie-8/afrispeech-200` at revision `cafdc16`, because access to the official, gated set
  was still pending. Whether it equals the official test split is not known.
- Noisy speech was not measured.
- Replies are not streamed into speech as the model writes: the back end sends a reply
  only after its checks have read the whole of it, so the first sentence waits for the
  last.
- Time to first audio is measured at the server only, from a finished recording to the
  sound file of the first sentence received; the browser's 0.7 s end-of-speech pause, the microphone and
  playback are not in it.

## 11. Targets

**Fixed**

- Zero cases of one customer's data reaching another in the red-team suite
- No data-changing action without a confirmation step

**Provisional**

Set from what a customer would tolerate, before any measurement. They may be revised
once, with the reason recorded. They are never adjusted afterwards to fit the
results.

| Measure | Provisional target |
|---|---|
| Confidently wrong answers | 5% or fewer. Declining or handing off is allowed and counted separately. |
| Answers grounded in retrieved documents | 95% or more of answers given. **Not measured**: see section 15. |
| Retrieval coverage@5: every fact the answer needs is stated by a document in the top 5 | 90% or more |
| Correct tool and arguments | 90% or more of tool calls |
| Text: time to first token, 95th percentile | 2 seconds or less |
| Text: full answer, 95th percentile | 15 seconds or less |
| Voice: time to first audio | 1.5 seconds or less at the median, 3 seconds or less at the 95th percentile |
| Voice: word error rate | No target. Reported by accent. |
| τ²-bench telecom | No target. Reported with the comparability caveat. |

A missed target is a finding to report, not a reason to change the target.

**Where the targets stand** (one run of each configuration; correct by rule; the
answering pipeline, not the served agent).

On the development baseline, the questions the system was developed on:

- Coverage@5: 82.9% against 90%. **Missed.**
- Time to first token, 95th percentile: 4.48 seconds against 2. **Missed.** Timed from
  the chat request to the first token of the reply; the search before it is not
  counted.
- Confidently wrong answers: 382 of 3,096 scored answerable questions were answered
  and wrong by rule (12.3%) against 5%, with 2,586 of them answered at all.
  **Missed.** I read the target as a share of the answerable questions scored; it is
  also missed as a share of all scored questions (403 of 3,400, 11.9%; to regenerate: counted
  from the run's rows; no committed command) and of the answers given (382 of 2,586,
  14.8%).

On the final configuration (the baseline prompt with reranking):

- Coverage@5: 92.7% on development, in-sample, with the reranker chosen on
  development questions. On held-out, 1,261 of 1,360 answerable questions (92.7%)
  with reranking against 1,172 (86.2%): the target is met on held-out by the reranked
  configuration and missed by the baseline.
- Confidently wrong answers: 392 of 3,096 (12.7%) on development; on held-out 164 of
  1,306 (12.6%) against the baseline's 173 (13.2%). **Missed** by both.
- The wait, search included, 95th percentile: 5.58 seconds on development; on
  held-out 5.98 seconds against 4.45. **Missed** by both.

Not measured or not computed:

- Correct tool and arguments: **not yet computed**. The task runs are scored by
  outcome, and no command gives a share of tool calls. It does not apply to the
  answering pipeline, which has no tools.
- Grounding: **not measured** (section 15).
- Full-answer time: **not yet computed by a committed command**. With thinking on the
  reply only begins at 37.65 seconds at the 95th percentile, so that target is missed
  for that change.
- Voice: time to first audio missed by the server's part alone (8.7 s median, 14.7 s at
  the 95th percentile); word error rate reported by accent, with no target
  ([evaluation report](eval-report.md), section 10).

On 15 December the one revision each provisional target is allowed was not used.
Time to first token and confidently wrong answers stay missed. Coverage@5 is met
by the final configuration. The misses stand as findings.

## 12. What would show the implementation is right

- An eval report regenerated by one command, with confidence intervals
- An ablation table showing what each component added and cost
- The power calculation that justifies the sample sizes
- The automatic marker's measured agreement with hand verdicts
- The blind-label agreement rate
- A result on the τ²-bench telecom tasks
- Red-team results, including attacks that still succeed
- Latency at the median and 95th percentile against the budget
- A count of failures by cause
- A CI gate that fails on regression
- The task, adversarial and answering runs made on the agent the app serves, each
  with a record of what it was built from and of the data it started on

## 13. Order of work

1. This design, the power calculation and the dataset licence checks
2. Data: the facts, the knowledge base, the mock API, the question sets, labelling
3. Baseline and eval harness
4. Measured iterations, one change at a time
5. Tool calls and safety
6. The served agent, the web app and its audit, and the same evaluation sets run on
   that agent (added 10 and 14 December)
7. Voice (section 10)
8. Load test and the scaling write-up, argued from measured numbers
9. A two-page case study and a three-minute demo video

## 14. Risks

| Risk | Response |
|---|---|
| Full runs take longer than estimated | Measure at the baseline, then resize with the power calculation |
| A dependency does not support the newest Python | Happened: `onnxruntime` had no 3.15 wheel. The project uses 3.14. |
| A dataset's licence blocks use or redistribution | Use a download script, or drop the dataset |
| Memory pressure with model, embeddings and speech loaded together | Measure headroom, load on demand, keep Docker off |
| The 8B model is weak at tool calling | That is a finding. Report it. |
| Machine-written questions lack diversity | Reword with a second model, measure how often the rewording changes the question, and state the residual |
| The generated data has defects of its own | Happened (record 18). Count each by rule, keep the data as built, and give every result a second time with the affected questions left out. |

## 15. Changes since approval

| Date | Change | Reason |
|---|---|---|
| 2 Dec 2026 | Python 3.14, not 3.15 | `onnxruntime` had no 3.15 wheel |
| 2 Dec 2026 | No vector database | Exact search over about 3,000 documents. Its latency has not been measured. |
| 2 Dec 2026 | τ²-bench has 114 telecom tasks in its base set, not 50 | Counted in the benchmark's repo |
| 3 Dec 2026 | Retrieval target is coverage@5, not recall@5. Coverage@k is reported in place of recall@k, MRR and nDCG. | A question has many interchangeable relevant pages, so recall@5 cannot reach 90% (record 6) |
| 3 Dec 2026 | Documents stay template-built; only questions are reworded by a model | A rewrite could alter a stated value and break the answer key (record 5) |
| 3 Dec 2026 | The 1,400-question subset decides nothing; each change is tested once on the full development set with Holm's correction | The screen-then-confirm rule had no sound pass criterion (record 10) |
| 3 Dec 2026 | Six changes under the acceptance rule, three measured outside it | A smaller model, tool calling and guardrails are scored on other sets |
| 4 Dec 2026 | Of the 200 blind labels, the 140 development ones are done first and the 60 held-out ones after the changes are decided | So that held-out questions are not read while choices are still being made (record 11). Changed on 9 December, below. |
| 8 Dec 2026 | The judge model is not used. Scoring rests on the rule, checked against my verdicts. | The judge did not reach the agreement set for it (record 9) |
| 8 Dec 2026 | The grounding target (95%) is stated as not measured | The only measure of grounding was the judge's, and it is not validated: no hand label of grounding exists |
| 8 Dec 2026 | Departure, stated: the judge was chosen for memory and speed, not by comparing two candidates against my labels | Only one candidate fits this machine comfortably |
| 8 Dec 2026 | The one revision of the provisional targets is taken after the changes are decided, not straight after the baseline. | So that a target is not moved while results are coming in. Closed on 15 December: the revision is not used. |
| 8 Dec 2026 | Search by section (the design's "chunking") is built, checked without a model, and not run | 13 long documents in 3,228: this knowledge base cannot answer the chunking question, and the check showed coverage at five lower by section, not higher (record 7) |
| 8 Dec 2026 | Every full-set result is one run at temperature 0 with one seed, and no full run has been repeated. What was checked instead: two pairs of 300-question runs of one configuration, made about 16 hours apart with the knowledge base rebuilt between them (`scripts/repeat_agreement.py`; `runs/repeat-smoke-reworded-d02a1a5.json`, `-templates-`). Where the request looks the same in both runs (same wording, same documents in the same order, same number of prompt tokens), every reply is the same text: 239 of 239 in reworded wording and 250 of 250 as templates. The two pairs are one check, not two: the same 300 questions and the same two sessions. Between the reworded smoke run and the first 300 rows of the development baseline, on the rebuilt knowledge base, it is 288 of 288 (`runs/repeat-smoke-reworded-against-development-d02a1a5.json`; one model load and one order of requests) | A full repeat is about 4 hours. That a full run would repeat exactly is an assumption, stated beside every result: no differing reply in 239 questions is consistent with a true rate of up to about 1.6% (Wilson, 95%), which over a full development run is about 50 replies, the size of the smallest change the acceptance rule can detect. Not covered: thinking on, dense or fused search, reranking, the tool-use tasks, the adversarial set, tau-bench, another seed, a temperature above 0, another machine or Ollama version. The records of these runs hold no temperature, thinking setting, reply limit or prompt hash |
| 8 Dec 2026 | Traces are written to a file with personal details removed. The link to the trace viewer is built and not yet tried; it is proved once with the demo, after the evaluation is finished | The evaluation comes first |
| 8 Dec 2026 | A repeated tool call is recognised by its identical arguments within the session, not by a key the client sends | The model cannot be trusted to carry a key, and the purpose (no change made twice) is met and tested |
| 9 Dec 2026 | The known defects of the generated data are kept, not rebuilt. Each is counted by rule, and every result is given a second time with the questions left out whose key or label is known wrong | A rebuild changes the knowledge base and held-out answer keys and means running every configuration again; this is a proof of concept on a shared machine (record 18) |
| 9 Dec 2026 | The final configuration is the baseline prompt with reranking. Thinking on and the strict prompt are accepted alone and left out. No run combines two changes. | Record 17 |
| 9 Dec 2026 | The 60 held-out blind labels and the 240 held-out answer keys were done before the six changes were decided and before the held-out run: a dated exception to the order of 4 December | The decision is one command on a frozen rule and saved replies, which my reading of held-out questions cannot move. Nothing about the agent, prompt, search, scoring rule or wording is changed from held-out rows (record 11) |
| 10 Dec 2026 | The project gains one integrated agent (the conversation loop with tools, given the final search), a small web app over it with an audit of each turn, a written protocol for open sessions before the first one, and push-to-talk voice on the same app after | The fixed question sets say what the agent does on generated questions. The app is for what it does with new, hand-typed input, where every decision can be read. Stated with it: the integrated agent is not what the answering results were measured on, and a live session gives an audit and counts, not a rate with an interval. The push-to-talk voice in this row was withdrawn on 17 December. |
| 10 to 11 Dec 2026 | Two things tried in front of the agent and removed: a keyword gate on the customer's message, then a separate step that labels each message | Record 15 |
| 11 Dec 2026 | The first page (a Gradio page over an earlier service) is replaced by a front end in a repository of its own over the chat server's routes | Record 19 |
| 11 Dec 2026 | PostgreSQL is the only database (SQLite fully removed on 15 December) | Record 14 |
| 11 Dec 2026 | The served agent decides each step under a schema, and code owns the identity check, confirmations and what is said about a waiting change | Record 15 |
| 15 Dec 2026 | The one revision of the provisional targets is not used. Time to first token and confidently wrong answers stay missed. Coverage@5 is met by the final configuration. | The misses are findings. A revision made with the held-out result already known would fit the target to the result. |
| 15 Dec 2026 | Every evaluation run drives the agent the app serves, built in one place. The earlier tool loop is removed. | Record 16. The cost: the task and adversarial sets were run again on the served agent, which had been designed after reading the earlier results |
| 17 Dec 2026 | The voice narrowing of 15 December is withdrawn. Section 10 stands: Silero voice activity detection, barge-in, sentence-by-sentence streaming, word error rate on the named speech sets, and time to first audio. | A microphone that fills the text box and a control that reads a reply aloud were being treated as the voice channel. They are speech engines on the text chat. They are not a measured voice path. |
| 17 Dec 2026 | The held-out measurement is closed without the held-out replies being marked by hand. | Scope is a proof of concept. Every held-out score says the rule was checked on development replies only. |
| 17 Dec 2026 | No model run before one final session at the end; that session ran on 18 December; the AfriSpeech word error rate followed on 19 December, with the speech engine alone. | The machine is shared. |
| 19 Dec 2026 | Voice departures: Common Voice 28.0; AfriSpeech from the `evie-8` re-upload; noisy speech not measured; replies not streamed; time to first audio at the server only (section 10). | The current release; the official AfriSpeech access was pending; the reply checks need the whole reply. |

Not yet done from this design, and stated as such in the report: the open phrasing
datasets (Bitext, Talkmap) are not used; no smaller comparison model has been run;
the served agent's answering run has not been checked; no held-out reply has been
marked by hand; the protocol for open sessions is drafted and not
agreed, and no open session has been held; the trace viewer has not been tried; the scaling write-up is not written, and the load test was run once (`load-d22f212`) and supports no reply time against users; the rebuilt version (a new chat for each message) has not been run.
