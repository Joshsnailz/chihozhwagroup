# 13. A result counts only from a clean commit, with a record beside it

Status: accepted, 3 and 4 December 2026. Extended on 15 December 2026 to runs that
use a database.

## Context

The claim of this study is that a reader can regenerate every number. That fails in
ordinary ways: a run made from edited code, a score computed by a newer rule than the
one named, two runs compared that were asked different questions, a data rebuild that
quietly changes the answer keys.

Several of these happened here before the checks existed, and each was found by
checking the work, not by luck.

## Decision

1. **Every run of the project's own runners writes a record beside its rows**
   (`run.json`): the commit, the model's digest and quantisation, the settings, hashes
   of the inputs, and the versions of the tools it ran on. What the record holds grew
   over the project, and I state the gaps:
    - The development baseline (the reference run of every comparison) was started
      before temperature, thinking, the output limit and the hashes of the prompt and
      reply schema were recorded. From the code at its commit they were temperature 0,
      thinking off and 300 tokens; later runs record them.
    - Answering runs record the hashes of the questions, the wording and the knowledge
      base, not of the facts files. Task and adversarial runs record the facts too.
    - The two external benchmark runs have no record yet (record 12).
    - Runs of the agent the app serves (tasks, adversarial cases, answering) record
      the hashes of its instructions, its tool descriptions and its decision schema,
      of the facts and of the reranker's files, and the number of knowledge-base
      documents, all taken from the one place the agent is built (record 16).
2. **A resumed run stops if anything in the record has changed.** Long runs are
   resumable because the machine is a laptop. A resume on different code or data would
   mix two experiments in one file.
3. **Scoring is separate from answering.** Replies are saved, and `--rescore` marks
   them again without the model. A change to the rule costs seconds, not hours, and
   every run can be scored at one commit.
4. **A comparison stops unless both runs were scored at the same clean commit and
   made from the same questions and wording.**
5. **The decision command stops unless every score is from the commit it is run at**,
   and that checkout has no change or untracked file.
6. **A sheet or an output file that exists is never written over.** The one exception
   is a rescore, which rewrites a run's scores in place and adds the commit it was
   rescored at to the run's record.
7. **Data lives outside the repo**, on an external drive behind one configured path.
   The repo holds the facts and the code that builds everything else from them.
8. **Queued runs execute from a clean checkout at a named commit**, which is not
   edited while they run, so work on the code cannot reach a run in progress.
9. **A run whose tools change data gets a database of its own**, cloned from a seeded
   one (record 14), and its record keeps a fingerprint of the mock world as it was
   before the first task and whether that equals what the seed generates. Each task
   also checks, before its first turn, that what it was built on still holds.

## What it cost, once

When a price-formatting defect was found in the knowledge base on 4 December, the fix
changed 92 documents and the answer text of 39 answering-set keys and 95
retrieval-set keys (**to regenerate**: counted at the time, with no committed
command). Every figure from before the rebuild was set aside and the runs made again. No figure from before the rebuild is shown beside one
from after it.

## Consequences

- A run started with one stray file in the checkout cannot be decided and has to be
  made again. That is strict on purpose.
- The record makes a result traceable. It does not make it right: that is what the
  hand checks (record 9) are for.
- A result is tied to its commit, and sometimes only to its commit. The task and
  adversarial runs made before 15 December are of an earlier tool loop on an earlier
  database. The code that scored them is no longer in the tree, so they cannot be
  scored again at the tip: they stand as recorded, and their counts are regenerated
  from commit `40d8022`. Every saved output of a count or a comparison carries the
  commit it was written at in its name for the same reason.
- That was affordable once, before any full run existed. When more defects were
  found after the full runs, I kept the data as built and reported both ways
  (record 18).
- One seed and one run per configuration. The records make a repeat exact; they do not
  measure run-to-run variation, which is checked only as far as two pairs of
  300-question runs go (record 10).

## Sources

- `src/chihozhwagroup/provenance.py`, `scripts/compare_runs.py`,
  `scripts/decide_changes.py`, and their tests.
- The rebuild: commit `d7e3063`.
