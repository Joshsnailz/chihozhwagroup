"""Write the sheet the answer keys of the gold questions are checked in by hand.

The answer keys are worked out by code from the facts. 200 of the gold questions are
labelled blind (`labelling_sheet.py`). The rest are checked with the key in view: each
row has the question, the form the agent is asked, what the key says to do, the key,
and the facts the key was worked out from. This writes those rows to a CSV file with
empty columns for the verdict.

    uv run python scripts/gold_key_sheet.py --split development --blind-sheet data/labels/gold-blind-development.csv --out data/labels/gold-keys-development.csv

Each row:

- question: the plain form the answer key belongs to.
- as_asked: what the agent is sent, the reworded form where one was accepted.
- expected: what the key says is the right thing to do: `answer`, `decline` or
  `hand_off`.
- key: the answer the key holds, or for a hand-off the team.
- rests_on: the facts the key was worked out from, one a line, with the value the key
  used, as the facts files hold it (a price is in pence, a date is year-month-day).
  Where a fact has had another value, the line gives the day of each change, the value
  before it and the value now, and marks a value that is no longer the current one. A
  procedure's order of steps is followed by its steps, each with who does it and its
  text. A question to decline rests on no fact.

The columns to fill in:

- verdict: `right`, `wrong` or `unsure`. Right: `expected` and `key` are the right
  action and answer to `question`. Unsure is for a row that cannot be called, and is
  counted apart.
- asks_something_else: `yes` where `as_asked` no longer asks what `question` asks,
  because the rewording changed it. Left empty otherwise.
- note: what is wrong, or anything else.

The file can be copied elsewhere, filled in and copied back. A row holds what is needed
to judge whether its key follows from the facts shown: a value looked up, a sum, a
comparison, a change and its date, a step. It does not hold what a fact not shown
would add. A question to decline rests on none: its key says the company's facts hold
no answer, which no row can show, so `scripts/search_kb.py` and the files in `facts/`
are there for those rows and for any row the facts shown do not settle.

The marker sees the key and the facts it came from, so a verdict here says whether the
key follows from those facts and from what the company's policy means, as the marker
reads it. It is not blind: that is what the blind labels are for.

What is written: the gold questions of one split that are not blind-labelled
(`gold_blind`), in the order of the question file. A sheet holds one split.

The blind labels come first. A row here shows an answer key and the values of the facts
under it, and a blind label is worth what it is only if the marker had not been shown
them. So `--blind-sheet` takes the filled sheets of blind labels
(`labelling_sheet.py`), and:

- The sheet of a split is written only once that split's blind labels are all filled in.
- A question that has the answer key of a blind question of the other split, or shows
  a fact one rests on, is kept back while that split's blind labels are still to do.
  The facts a row shows are the ones its key rests on and, under a procedure's order
  of steps, who does each step. The record lists the ids kept back.
- The rows kept back are written to a sheet of their own once both filled blind sheets
  are given: `--already-in` names the earlier sheet of the split, and the rows in its
  record are not written again. Each sheet is counted by itself.

The held-out questions are kept for one run at the end. So the order is: the
development sheet, after the development blind labels; then, once the planned changes
have been decided, the held-out blind labels; then the held-out sheet and the
development rows kept back, before the held-out run.

The sheet is written only from a commit with nothing changed, and only where the facts
folder is the one the question file was built from. A record is written beside it
(`.json` in place of `.csv`): the commit, the subset and split, the hashes of the
question file, the facts, the wording files and the knowledge base, the ids kept back,
and for each row a hash of its cells as written and whether it is in a reworded form.
`gold_key_counts.py` reads the filled sheet back. A sheet that exists is never written
over.
"""

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import label_agreement as labels

from chihozhwagroup import provenance
from chihozhwagroup.baseline import load_questions, wording_inputs
from chihozhwagroup.config import data_path
from chihozhwagroup.facts import Facts, Procedure, load_all
from chihozhwagroup.mockdata import facts_hash

COLUMNS = (
    "number",
    "id",
    "question",
    "as_asked",
    "expected",
    "key",
    "rests_on",
    "verdict",
    "asks_something_else",
    "note",
)
# What the sheet is written with: everything but what is filled in.
WRITTEN = COLUMNS[1:7]
# The accepted rewordings the baseline is given.
WORDING = ("data/rewording-full/reworded.jsonl", "data/rewording-declines/reworded.jsonl")
# The questions labelled blind: their keys are never written here.
BLIND = "gold_blind"


@dataclass(frozen=True)
class Held:
    """What the facts files hold beside a fact's value, by the fact's id."""

    # The value today.
    now: dict[str, Any] = field(default_factory=dict)
    # Each change in the order it was made: the day, and the value before it.
    changes: dict[str, list[tuple[str, Any]]] = field(default_factory=dict)
    # A procedure's steps in order: the step's id, who does it, and its text.
    steps: dict[str, list[tuple[str, str, str]]] = field(default_factory=dict)


def held(areas: list[Facts]) -> Held:
    found = Held(now={atom.id: atom.value for facts in areas for atom in facts.atoms()})
    for facts in areas:
        for kind, entity in facts.entities():
            for change in sorted(entity.changes, key=lambda c: c.changed_on):
                found.changes.setdefault(f"{kind}.{entity.id}.{change.field}", []).append(
                    (change.changed_on.isoformat(), change.previous_value)
                )
            if isinstance(entity, Procedure):
                found.steps[f"{kind}.{entity.id}.step_order"] = [
                    (step.id, step.actioned_by, step.instruction) for step in entity.steps
                ]
    return found


def shown(value: object) -> str:
    """A fact's value as the facts file holds it, on one line."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(shown(item) for item in value) if value else "(none)"
    return str(value)


def rests_on(needs: list[dict], facts: Held) -> str:
    """The facts a key was worked out from, one a line, with what else the facts files
    hold that the key may turn on: a fact's earlier values, a procedure's steps."""
    lines = []
    for need in needs:
        atom = need["atom"]
        line = f"{atom} = {shown(need['value'])}"
        if need.get("item") is not None:
            line += f" [asked about: {need['item']}]"
        changes = facts.changes.get(atom, [])
        if changes:
            if need["value"] != facts.now.get(atom):
                line += " [an earlier value]"
            told = [f"changed on {day}, {shown(before)} before that" for day, before in changes]
            line += f" [{'; '.join(told)}; now {shown(facts.now.get(atom))}]"
        lines.append(line)
        lines += [
            f"  step {n}, {step}, done by the {who}: {text}"
            for n, (step, who, text) in enumerate(facts.steps.get(atom, []), 1)
        ]
    return "\n".join(lines)


def one_line(text: str) -> str:
    """A cell with its spacing evened out: a program may change line ends."""
    return " ".join(text.split())


def cells_hash(row: dict) -> str:
    """A hash of what the sheet was written with in this row."""
    written = [one_line(str(row[name])) for name in WRITTEN]
    return hashlib.sha256(json.dumps(written, ensure_ascii=False).encode("utf-8")).hexdigest()


def blind_labels_finished(sheets: list[Path], questions: Path, blind: dict[str, set[str]]) -> set:
    """The splits whose blind labels are all filled in, by the sheets given. Only whether
    a row is filled is looked at: no label is read."""
    finished = set()
    for path in sheets:
        record_file = path.with_suffix(".json")
        if not record_file.exists():
            raise SystemExit(f"{record_file} is not there, so what {path.name} is, is not known.")
        record = json.loads(record_file.read_text(encoding="utf-8"))
        split = record.get("split")
        written_from = record.get("inputs", {}).get("questions")
        if record.get("subset") != BLIND or split not in blind or written_from is None:
            raise SystemExit(f"{path} is not a sheet of blind labels for one split.")
        if written_from != provenance.file_hash(questions):
            raise SystemExit(f"{path} was written from another question file than {questions}.")
        rows = labels.read_sheet(path)
        if {row["id"] for row in rows} != blind[split] or len(rows) != len(blind[split]):
            raise SystemExit(
                f"{path} does not hold the {len(blind[split])} blind-labelled {split} "
                "questions, one row each."
            )
        to_do = sum(1 for row in rows if not labels.filled(row))
        if to_do:
            raise SystemExit(
                f"{to_do} of the {len(rows)} blind labels in {path.name} are still to do. "
                "The blind labels are finished before answer keys are shown."
            )
        finished.add(split)
    return finished


def facts_shown(question: dict, facts: Held) -> set[str]:
    """Every fact a question's row shows: the ones its key rests on, and under a
    procedure's order of steps who does each step."""
    atoms = set()
    for need in question["needs"]:
        atoms.add(need["atom"])
        stem = need["atom"].removesuffix("step_order")
        atoms |= {f"{stem}{step}.actioned_by" for step, _, _ in facts.steps.get(need["atom"], [])}
    return atoms


def shares_with(question: dict, others: list[dict], facts: Held) -> bool:
    """Whether a question has the answer key of one of the others, or its row would show
    a fact one of them rests on."""
    keys = {other["key"] for other in others}
    atoms = {need["atom"] for other in others for need in other["needs"]}
    return question["key"] in keys or bool(facts_shown(question, facts) & atoms)


def written_before(sheets: list[Path], subset: str, split: str) -> dict[str, list[str]]:
    """The ids of the rows of earlier sheets of this subset and split, by the sheet's name."""
    found = {}
    for path in sheets:
        record_file = path.with_suffix(".json")
        if not record_file.exists():
            raise SystemExit(f"{record_file} is not there, so what {path.name} holds is not known.")
        record = json.loads(record_file.read_text(encoding="utf-8"))
        if (record.get("subset"), record.get("split")) != (subset, split) or "row" not in record:
            raise SystemExit(f"{path} is not an earlier sheet of the {split} {subset} keys.")
        found[path.name] = list(record["row"])
    return found


def sheet(questions: list[dict], facts: Held) -> list[dict]:
    """One row for each question, in the order of the question file."""
    empty = dict.fromkeys(COLUMNS[7:], "")
    return [
        {
            "number": n,
            "id": q["id"],
            "question": q["plain"],
            "as_asked": q["text"],
            "expected": q["expected"],
            "key": q["answer_text"],
            "rests_on": rests_on(q["needs"], facts),
        }
        | empty
        for n, q in enumerate(questions, 1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument(
        "--wording",
        type=data_path,
        nargs="*",
        help="files of accepted rewordings, as given to the baseline (default: both of its)",
    )
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--facts", type=data_path, default="facts")
    parser.add_argument("--subset", default="gold")
    parser.add_argument(
        "--blind-sheet",
        type=data_path,
        nargs="+",
        required=True,
        help="the filled sheets of blind labels: this split's, and the other's once it is done",
    )
    parser.add_argument(
        "--already-in",
        type=data_path,
        nargs="*",
        default=[],
        help="earlier sheets of this split: the rows in their records are not written again",
    )
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument("--out", type=data_path, required=True)
    args = parser.parse_args()
    wording = [data_path(file) for file in WORDING] if args.wording is None else args.wording
    if args.out.suffix != ".csv":
        raise SystemExit(f"{args.out} is not a .csv file. The record beside it is the .json.")
    record = args.out.with_suffix(".json")
    for file in (args.out, record):
        if file.exists():
            raise SystemExit(f"{file} is already there, and is not written over.")
    at = provenance.commit()
    if not at or at.endswith("-changed"):
        raise SystemExit(
            "The sheet is written only from a commit with nothing changed, so that it can "
            "be written again."
        )
    built = args.questions.with_name("manifest.json")
    built_from = json.loads(built.read_text(encoding="utf-8")) if built.exists() else {}
    if built_from.get("facts_sha256") != facts_hash(args.facts):
        raise SystemExit(
            f"{args.facts} is not the facts folder {args.questions} was built from "
            f"(by {built}), so the facts shown would not be the ones under the keys."
        )
    everything = [
        json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line
    ]
    blind: dict[str, list[dict]] = {"development": [], "held_out": []}
    for q in everything:
        if BLIND in q.get("subsets", []):
            blind[q["split"]].append(q)
    finished = blind_labels_finished(
        args.blind_sheet,
        args.questions,
        {name: {q["id"] for q in qs} for name, qs in blind.items()},
    )
    if args.split not in finished:
        raise SystemExit(
            f"The blind labels of the {args.split} questions come before their answer keys "
            "are shown: give the filled sheet with --blind-sheet."
        )
    still_blind = [q for name, qs in blind.items() if name not in finished for q in qs]
    # The same reading of the wording files as a run's, with the same stops.
    earlier = written_before(args.already_in, args.subset, args.split)
    done = {name for ids in earlier.values() for name in ids}
    wanted = [
        q
        for q in load_questions(args.questions, args.subset, wording, args.split)
        if BLIND not in q.get("subsets", []) and q["id"] not in done
    ]
    facts = held(load_all(args.facts))
    questions = [q for q in wanted if not shares_with(q, still_blind, facts)]
    kept_back = [q["id"] for q in wanted if shares_with(q, still_blind, facts)]
    if not questions:
        raise SystemExit(
            f"No {args.split} question in {args.questions} is in the subset {args.subset}, "
            f"not in {BLIND}, not in an earlier sheet, and free to be shown."
        )
    rows = sheet(questions, facts)
    # The record is worked out first: if an input cannot be read, no sheet is left
    # behind without one.
    inputs = {"questions": args.questions} | provenance.kb_inputs(args.kb) | wording_inputs(wording)
    made = {
        "commit": at,
        "subset": args.subset,
        "left_out": BLIND,
        "split": args.split,
        "inputs": {name: provenance.file_hash(path) for name, path in inputs.items()}
        | {"facts": facts_hash(args.facts)},
        "blind_labels_finished_for": sorted(finished),
        "already_in": {name: len(ids) for name, ids in earlier.items()},
        "kept_back": {
            "because": (
                "Each has the answer key of a blind-labelled question whose label is still "
                "to do, or rests on a fact one rests on. They are written once those "
                "labels are finished."
            ),
            "ids": kept_back,
        },
        "rows": len(rows),
        "rows_reworded": sum(1 for q in questions if q["wording"] == "reworded"),
        "row": {
            row["id"]: {"cells_sha256": cells_hash(row), "reworded": q["wording"] == "reworded"}
            for row, q in zip(rows, questions, strict=True)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    record.write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    print(
        f"{made['rows']} {args.split} questions written to {args.out}, "
        f"{made['rows_reworded']} of them in a reworded form."
    )
    if kept_back:
        print(
            f"{len(kept_back)} more are kept back until the other split's blind labels are "
            "finished: each shares an answer key or a fact with one of those questions."
        )


if __name__ == "__main__":
    main()
