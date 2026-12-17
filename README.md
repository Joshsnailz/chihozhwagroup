# Chihozhwa Group: intelligent customer support

An evaluation-led case study. The question it answers: how far can an 8B open model on
a 16 GB laptop go as a telecom customer support agent, and where does it break?

Chihozhwa Group is an invented company. Its products, prices, policies and customers
are invented for this project.

## What is in it

- A support agent for an invented telecom, on `qwen3:8b` through Ollama, with a mock
  customer database and API, a knowledge base of 3,228 pages, and a chat server with an
  admin view of every conversation. The web front end is in a repository of its own,
  [chihozhwagroup-web](https://github.com/Joshsnailz/chihozhwagroup-web).
- An evaluation: 5,000 answering questions, split into development and held-out sets,
  put to a one-turn answering pipeline on the same model; tool-use tasks and cases with
  planted instructions for the agent; and a scoring rule whose agreement with marking by
  hand is measured.
- The record of how it was built: a baseline first, then one change at a time, each with
  its measured effect, including the changes that lost.

## Documentation

| Document | What it covers |
|---|---|
| [Design](docs/design.md) | The question, the non-goals, the targets set before the code, and how the system is built |
| [Evaluation report](docs/eval-report.md) | What was measured, what was decided from it, and what still fails |
| [Threat model](docs/threat-model.md) | What an attacker can try, what stops it, and what was measured |
| [Statistical power](docs/power.md) | What size of difference the question sets can and cannot detect |
| [Decision records](docs/adr/index.md) | One page for each decision, with the options, the evidence and the cost |
| [What each file is](docs/reference.md) | A row for every module and script |

The same pages are published from `main`, once GitHub Pages is set to deploy from
GitHub Actions, as a site with a menu and search: <https://joshsnailz.github.io/chihozhwagroup/>.

## Results in brief

Every score is correct by rule (scored by a rule in code, frozen before any change was
decided), from one run of each
configuration of a one-turn answering pipeline, not of the agent the chat app serves.
Development questions are the ones the system was developed on (in-sample). The held-out
set is split off by product and policy over the same knowledge base, with recorded
exceptions. The [evaluation report](docs/eval-report.md) gives each figure with its
interval, its limits and the command that produces it.

| Configuration | Development, in-sample (3,400 scored) | Held-out (1,446 scored) |
|---|---|---|
| Baseline: keyword search, five pages, one prompt | 2,418 (71.1%) | 1,032 (71.4%) |
| The same with a reranker over the best 50 pages | 2,634 (77.5%) | 1,146 (79.3%) |

- Reranking gained 7.9 points on the held-out questions (95% interval 5.6 to 10.3). No
  reranked reply has been checked by hand, and the reranker was chosen on development
  questions.
- Of six planned changes, three were accepted on development under an acceptance test
  fixed in advance, each alone against the baseline. Reranking: +6.4 points. Thinking mode: +5.2
  points, but the reply starts after a median of 14.1 s (95th percentile 37.65 s), 32
  questions got no reply, hand-off requests right fell from 23 to 14 of 24, and
  answerable questions declined rose from 196 to 479. A stricter hand-off prompt: +1.8
  points, about half of it hand-offs turned into declines, with no fewer wrong answers.
  Whole-document dense search, alone and fused with keyword search, each scored
  significantly worse than the baseline, and one change was not run. Only reranking has
  a held-out run.
- Two targets set before the code are missed by every configuration measured: answers
  given and wrong (12.6% of the held-out answerable questions the rule scores, 164 of
  1,306, with reranking, against 5% or fewer) and the wait for the reply to start (5.98 s at the 95th percentile with the
  search in it, against 2 s).
- Results for the agent the chat app serves, measured through the same tasks and cases,
  are pending.

## Status

Work in progress. The facts and the generators for the data, the baseline, the support app's agent, the task and
adversarial sets that measure it, the checks and the documents are in the repo. Licence
files are not yet.

## Setup

Requires `uv`, PostgreSQL 16 and Ollama with `qwen3:8b` pulled. The project runs on
Python 3.14.

```
uv sync --all-groups
```

PostgreSQL is the only database. Two settings say where it is, each in the environment
or in a `.env` file beside `pyproject.toml` (not committed), and each a URL of the form
`postgresql+psycopg://user:password@host:port/name`:

- `CHIHOZHWA_DATABASE_URL` is the database that holds the mock customers, the knowledge
  base and the support app's own tables. It has to exist. It is filled from the facts,
  and filled again the same, with
  `uv run python -m chihozhwagroup.seed` (below).
- `CHIHOZHWA_TEST_DATABASE_URL` is a database the tests connect through. They keep
  nothing in it: each makes scratch databases of its own on that server, named
  `chihozhwa_t_` and a random part, and drops them, so its role needs the right to
  create databases. Without the setting, or with no server answering, the tests that
  need a database are skipped.

Built data, run outputs and downloaded models go to the data folder set by
`CHIHOZHWA_DATA_DIR` (default `data/`, not committed). The server and the runners use a
reranker, fetched once:

```
uv run python scripts/fetch_reranker.py cross-encoder/ms-marco-MiniLM-L6-v2 --revision 233902d25c44 --out data/models/ms-marco-MiniLM-L6-v2
```

```
uv run python -m chihozhwagroup.seed
```

```
uv run pytest
```

Tests marked `live` call the real model and are skipped when Ollama is not running.
To leave them out:

```
uv run pytest -m "not live"
```

The one test marked `voice` runs `ffmpeg`, `whisper-cli` and Piper with their model files
and calls no chat model. It is left out of every run, whatever `-m` asks for, unless asked
for as below, and is then skipped where a tool or a model file is missing:

```
CHIHOZHWA_VOICE_TESTS=1 uv run pytest -m voice
```

## Voice

The design's voice channel is not this. That channel is Silero voice activity detection,
barge-in, and the reply streamed into speech as the model writes it, scored on word error
rate by accent and on time to first audio. None of that is built, and none of it has been
measured.

What is built is speech-to-text and text-to-speech on the text chat. The customer holds a
button and speaks. The recording goes to the back end, which answers with its words
(`ffmpeg`, then whisper.cpp's `whisper-cli` with the multilingual small model, read as
English). The web app shows that transcript before it is sent, and sends it through the
same route as a typed message, so a spoken turn is recorded and audited exactly as a typed
one. A reply is spoken by the web app a sentence at a time: it asks the back end for a WAV
of each (Piper, the British English voice `en_GB-alba-medium`). Silence is judged by
loudness, not by Silero. That is a gap, not the voice design.

Nothing said is kept. A recording exists only in a temporary folder while it is read, and
neither the sound, the transcript nor a text to speak is logged. What the customer then
sends as a message is recorded as any message is.

Voice needs `ffmpeg` and `whisper-cli` on the path and the two model files, fetched once
to the data folder:

```
uv run python scripts/fetch_voice_models.py
```

Without them the app runs as before, and `GET /api/voice` says that voice is not available.

How well it recognises real speech has not been measured. What exists is a check that a
sentence spoken by the Piper voice is read back, and a first reading of the time it takes
(`scripts/measure_voice.py`). Nothing has been measured on accented or noisy speech, or
through a microphone. whisper-cli's voice activity detection is not used, because it needs
a further model file: a recording with no sound in it is answered as silence by its
loudness alone, so background noise can still come back as a word nobody said.

## What each file is

A row for every module and script is in [docs/reference.md](docs/reference.md).
