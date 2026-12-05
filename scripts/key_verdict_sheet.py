"""Write the sheet a sample of replies is marked right or wrong in by hand, each beside its key.

The scoring rule reads some kinds of answer key in ways that few replies of any one run
put to the test: a compare question's winner, one option named with neither put ahead, a
key of "the same", who does a thing, nothing to pay ("free" or £0.00), and a key that is
a whole sentence. This draws answered replies of those kinds from several runs and sets
each beside the answer key, with an empty column for the verdict.

    uv run python scripts/key_verdict_sheet.py --run data/runs/strict-development-645996d --run data/runs/hybrid-development-645996d --run data/runs/dense-development-645996d --out data/labels/key-verdicts-development.csv

Each row has what the agent was asked (`as_asked`), the answer key (`key`) and the
reply. The columns to fill in:

- verdict: `right`, `wrong` or `unsure`. Right: the reply gives the key's answer and
  says nothing against it. A reply to "which is better?" that gives both figures and
  does not say which is wrong. Unsure is for a reply that cannot be called, and is
  counted apart.
- asks_something_else: `yes` where the question as asked is no longer the one the key
  answers, because the rewording changed it. Left empty otherwise.
- note: anything else.

The marker sees the key, so these verdicts are not independent of it: they check how
the rule reads a reply against a key, not whether the key is right. That is checked by
the blind labels (`labelling_sheet.py`).

Nothing in the sheet says what the rule made of a reply, which run it is from or which
kind of key it was drawn for, and the rows are in a drawn order.
`key_verdict_agreement.py` reads the filled sheet back.

What is drawn: development questions with a reply that answers, leaving out every
question that is blind-labelled, has the answer key of one that is, or rests on a fact
that one of them rests on. A key here is often such a fact itself, and a reply states
the facts its question rests on, so neither is to give away an answer that is still to
be labelled blind. A reply may still state some other fact it found. Some keys
are then not drawn at all: a key of £0.00 is drawn only where no blind-labelled
question rests on its fact, and where none is, nothing to pay is drawn from keys of
"free" alone.

Up to `--per-kind` replies of each kind from each run, a run at a time in turn, the
scarcest kind first, and no question twice. A kind with fewer replies gives what it
has. Two questions may share an answer key; the record keeps each row's, and the
comparison counts them.

The runs have to have been made from one question file, wording and knowledge base, and
the sheet is written only from a commit with nothing changed, because the kinds are as
this code reads them. A record is written beside the sheet (`.json` in place of
`.csv`): the run, kind and answer key of each row, a hash of its cells as written, and
how many replies of each kind each run had. The record says which run and kind each row
is from, so it stays closed while the sheet is marked. A sheet that exists is never
written over.
"""

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import verdict_sheet as written

from chihozhwagroup import scoring
from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

COLUMNS = (
    "number",
    "id",
    "as_asked",
    "key",
    "reply",
    "verdict",
    "asks_something_else",
    "note",
)
COMPARE = "compare, any other reply"
ALONE = "compare, one option named and neither put ahead"
LEVEL = "compare, the key is the same"
WHO = "who does it"
FREE = "nothing to pay"
SENTENCE = "a sentence"
KINDS = (COMPARE, ALONE, LEVEL, WHO, FREE, SENTENCE)
# A key of this many words or more may lack one word in eight, by the rule.
SENTENCE_WORDS = 8


def kind_of(question: dict, reply: str) -> str | None:
    """Which of the readings above the rule gives this key, in the order the rule tries them."""
    answer, text = question["answer"], question["answer_text"]
    if isinstance(answer, (list, bool)):
        return None
    if question["type"] == "compare":
        if answer == "same":
            return LEVEL
        # With or without a sentence that cannot tell: the rule reads the lone option as
        # chosen only without one, and both halves of that reading are wanted here.
        alone = not scoring.put_ahead(question, reply) and len(scoring.named(question, reply)) == 1
        return ALONE if alone else COMPARE
    if "£" in text or re.fullmatch(r"\d+p", text) or text == "free":
        # An amount is read as an amount. Nothing to pay is "free" or an amount of nothing.
        return FREE if scoring.amounts_in_pence(text) == {0} else None
    if text in scoring.ACTORS:
        return WHO
    wanted = [token for token in scoring.words(text) if token not in ("the", "a", "an")]
    return SENTENCE if len(wanted) >= SENTENCE_WORDS else None


def to_mark(file: Path) -> dict[str, dict]:
    """The questions a reply may be drawn for: development, with an answer, and not blind.

    A question that shares its answer key with a blind-labelled one is left out too, and
    so is one that rests on a fact a blind-labelled one rests on: the sheet shows the key
    and a reply that states those facts, and that answer is still to be labelled without
    them.
    """
    lines = filter(None, file.read_text(encoding="utf-8").splitlines())
    asked = [json.loads(line) for line in lines]
    blind = [question for question in asked if "gold_blind" in question["subsets"]]
    keys = {question["key"] for question in blind}
    facts = {need["atom"] for question in blind for need in question["needs"]}
    return {
        question["id"]: question
        for question in asked
        if question["split"] == "development"
        and question["expected"] == "answer"
        and question["key"] not in keys
        and not any(need["atom"] in facts for need in question["needs"])
    }


def pools(questions: dict[str, dict], results: dict[str, dict]) -> dict[str, list[str]]:
    """The ids of a run's answering replies, by the kind of key each answers."""
    found: dict[str, list[str]] = {kind: [] for kind in KINDS}
    for i, result in results.items():
        if i not in questions or result["action"] != "answer":
            continue
        kind = kind_of(questions[i], result.get("reply") or "")
        if kind:
            found[kind].append(i)
    return found


def draw(
    by_run: dict[str, dict[str, list[str]]], per_kind: int, rng: random.Random
) -> list[tuple[str, str, str]]:
    """Rows as (run, kind, id), in a drawn order: each kind from each run in turn."""
    taken: set[str] = set()
    drawn = []
    # The kind with the fewest replies first, so that a commoner kind does not take its
    # questions.
    scarcest_first = sorted(KINDS, key=lambda kind: sum(len(f[kind]) for f in by_run.values()))
    for kind in scarcest_first:
        waiting = {
            run: rng.sample(sorted(found[kind]), len(found[kind])) for run, found in by_run.items()
        }
        for _ in range(per_kind):
            for run, ids in waiting.items():
                while ids:
                    i = ids.pop()
                    if i not in taken:
                        taken.add(i)
                        drawn.append((run, kind, i))
                        break
    rng.shuffle(drawn)
    return drawn


def cells_hash(row: dict) -> str:
    """A hash of what the sheet was written with in this row: everything but what is filled in."""
    cells = [written.one_line(str(row[name])) for name in COLUMNS[1:5]]
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode("utf-8")).hexdigest()


def made_from(record: dict) -> tuple:
    inputs = record.get("inputs", {})
    return (inputs.get("questions"), inputs.get("kb_content"), written.wordings(record))


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--run", type=data_path, action="append", required=True, dest="runs")
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--per-kind", type=int, default=9, help="of each kind from each run")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=data_path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".csv":
        raise SystemExit(f"{args.out} is not a .csv file. The record beside it is the .json.")
    record_file = args.out.with_suffix(".json")
    for file in (args.out, record_file):
        if file.exists():
            raise SystemExit(f"{file} is already there, and is not written over.")
    if len({run.name for run in args.runs}) != len(args.runs):
        raise SystemExit("A run is given twice.")
    at = commit()
    if not at or at.endswith("-changed"):
        raise SystemExit(
            "This checkout is not at a commit with nothing changed. The sheet is marked by "
            "hand once, and what it was drawn by has to be there to be run again."
        )
    records = {}
    for run in args.runs:
        run_record_file = run / "run.json"
        if not run_record_file.exists():
            raise SystemExit(
                f"{run_record_file} is not there, so what the run was made from is not known."
            )
        records[run.name] = json.loads(run_record_file.read_text(encoding="utf-8"))
    if len({json.dumps(made_from(record)) for record in records.values()}) != 1:
        raise SystemExit(
            "The runs were not made from the same questions, wording and knowledge base, so "
            "one key would not be the key of every reply set beside it."
        )
    if not args.questions.exists():
        raise SystemExit(f"{args.questions} is not there.")
    if file_hash(args.questions) != made_from(next(iter(records.values())))[0]:
        raise SystemExit(f"{args.questions} is not the question file the runs were made from.")
    questions = to_mark(args.questions)
    results = {run.name: written.replies(run) for run in args.runs}
    by_run = {name: pools(questions, results[name]) for name in results}
    drawn = draw(by_run, args.per_kind, random.Random(args.seed))
    rows = [
        {
            "number": number,
            "id": i,
            "as_asked": results[run][i]["text"].strip(),
            "key": questions[i]["answer_text"],
            "reply": results[run][i]["reply"],
            "verdict": "",
            "asks_something_else": "",
            "note": "",
        }
        for number, (run, _, i) in enumerate(drawn, start=1)
    ]
    made = {
        "commit": at,
        "questions_sha256": file_hash(args.questions),
        "runs": records,
        "seed": args.seed,
        "per_kind": args.per_kind,
        "rows": len(rows),
        "replies_of_each_kind": {
            name: {kind: len(found[kind]) for kind in KINDS} for name, found in by_run.items()
        },
        "drawn": {
            name: {
                kind: sum(1 for run, k, _ in drawn if (run, k) == (name, kind)) for kind in KINDS
            }
            for name in by_run
        },
        "row": {
            row["id"]: {
                "run": run,
                "kind": kind,
                "answer_key": questions[row["id"]]["key"],
                "cells_sha256": cells_hash(row),
            }
            for row, (run, kind, _) in zip(rows, drawn, strict=True)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    record_file.write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} replies of {len(args.runs)} runs written to {args.out}.")
    for name in by_run:
        print(f"  {name}: " + ", ".join(f"{made['drawn'][name][k]} {k}" for k in KINDS))


if __name__ == "__main__":
    main()
