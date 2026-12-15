# 14. PostgreSQL as the only database, with a clone for each evaluation run

Status: accepted, 11 December 2026. SQLite fully removed on 15 December 2026.

## Context

Until 11 December the mock telecom (customers, lines, bills, outages, tickets) lived
in a SQLite file. That suited an evaluation that ran one thing at a time:

- No server to run beside a model that already takes most of the machine's memory.
- A run that changes data needs a world of its own, so that what one run's tools did
  cannot reach the next. With SQLite that was a file copy into the run's folder.
- The file sat with the run's rows, so a run could be scored again later from what
  was beside it.

Then the project gained a web app (record 19): a chat server that holds several
conversations, writes a record of every step of every turn, and serves that record
to an admin who is reading while customers are chatting. That is several writers and
readers at once, a schema that changes as the app grows, logins with password hashes,
and JSON documents (each step's request and response) that an audit page filters and
pages through.

## Options

1. **Keep SQLite everywhere.** It can be made to work for one process. The audit
   tables, the migrations and the concurrent readers would all be fitted around a
   file database, and the app would not look like anything I would run in
   production.
2. **PostgreSQL for the app, SQLite for the evaluation.** Each keeps what suits it.
   But then the agent the app serves and the agent the evaluation drives talk to two
   different databases through two code paths, and a difference between them (a
   date type, a locking rule, the order of rows with equal keys) becomes a difference
   between what is served and what is measured. Record 16 exists to remove exactly
   that kind of gap.
3. **PostgreSQL only.**

## Decision

Option 3. PostgreSQL 16, run natively on the laptop, is the only database anywhere
in the repo.

- **One database, three schemas.** `world` holds the mock telecom and everything the
  mock customer API writes as tools are called (sessions, changes waiting for a
  confirmation, hand-overs, orders, the log of every call). `kb` holds the
  knowledge-base pages: one table is what a reader sees and is all that search reads;
  the tables that say which page states which fact are the answer key and are never
  searched. `app` holds the admins, the conversations and the audit of each turn.
- **Migrations own every table** (Alembic). `seed` fills a database from the facts.
- **Each evaluation run that changes the world gets a database of its own**, cloned
  from a seeded one when the run starts. PostgreSQL clones a database as a full copy
  on the same server. What the run's tools change stays in the clone. The clone is kept while the run is unfinished, because a resumed run
  goes on from the state its finished rows left; it is dropped when the last row is
  written, unless the run is asked to keep it.
- **A run records the world it started on.** The clone is taken from the app's
  database unless another is named, and a database that has been used by hand is not
  the world a fresh seed gives: a line left roaming, a failed identity check still
  counted. So the run's record keeps a fingerprint of the mock world before the first
  task (a hash over every row) and whether it equals what the seed generates, and
  each task says whether what it was built on still held when it began. For the
  evaluation runs I clone a database seeded freshly from the facts and never used by
  hand.
- **Only databases the project made are ever dropped**: a run's and a test's are
  named with fixed prefixes, and the drop refuses any other name.

## What stays reproducible from earlier commits

Moving the data did not change the data. The generator is the same code with the
same seed, and a test pins a hash of the default generated world so that a change to
it cannot pass unnoticed.

The results divide in two:

- **The answering runs** (the baseline, the six changes, the held-out pair) never
  used a database. That pipeline reads the knowledge base from its files and has no
  tools. Its code and the scoring rule are unchanged, so those runs can still be
  scored again at the tip.
- **The task and adversarial runs made before 15 December** ran an earlier tool loop
  against the SQLite API. Neither exists at the tip, and the scripts that read those
  run folders now refuse them. Those results stand as recorded at their own commits,
  and their counts are regenerated from commit `40d8022`. The same holds for the
  label step of record 15, whose evidence is at commits `a8e7c53`, `f296335` and
  `773323a`.

## Consequences

- There is a server to run. Setting up the project now needs PostgreSQL 16 and two
  connection strings, one for the app and one for the tests. Docker stays off while
  the model runs, so the server is native.
- The hosted checks start a PostgreSQL service. For the few days between the move
  and that change, every test that needed a database was skipped there; skipped
  tests are now listed in the check's output.
- A database can be cloned only while nobody else is connected to it, so the app's
  server is stopped before a run starts. On one laptop the app and a model run do not
  share the machine anyway.
- A clone is a full copy on disk for as long as a run lasts.
- The app and the evaluation share one schema and one way of reaching it. A fault in
  the database layer shows in both, which is the point.
- Admin passwords are stored as argon2 hashes, and the connection strings live in a
  file that is never committed.

## Sources

- `src/chihozhwagroup/db.py` (schemas, `run_database`, the prefixes),
  `migrations/versions/`, `src/chihozhwagroup/seed.py`,
  `src/chihozhwagroup/harness.py` (the clone, the fingerprint), and their tests.
- The pinned world hash: `tests/test_mockdata.py`.
- No figure in this record is a measurement. How long a clone takes on this machine
  is not measured.
