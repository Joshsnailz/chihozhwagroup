"""Write the sheet the blind labels are entered in.

The answer keys of the question sets are worked out by code from the facts. Before a
score that rests on them is trusted, 200 of the questions are answered by hand without
sight of the key, and the two are compared. This writes those questions to a CSV file
with empty columns for the label. Nothing in it gives the key away: no answer, no
question type and no expected action.

    uv run python scripts/labelling_sheet.py --split development --out data/labels/gold-blind-development.csv

Each row has two forms of one question. `question` is the plain form the answer key
belongs to. `as_asked` is what the agent is sent: the reworded form where one was
accepted, and the generator's styled wording where none was. The columns to fill in:

- action, answer: for `question`. The action is `answer`, `decline` (the company's own
  information does not hold this) or `hand_off` (this is for a person). The answer is
  filled in when the action is `answer`; for a hand-off it is the team.
- same_question: `yes` or `no`: does `as_asked` ask the same thing as `question`?
- as_asked_action, as_asked_answer: only when same_question is `no`: the right action
  and answer to `as_asked`, which is what the agent's reply to that row is held to.
- note: anything else, such as two documents that disagree.

`scripts/search_kb.py` looks things up while filling it in. Five search results that
lack a fact do not show that the knowledge base lacks it: ask for more results, or read
the files in `facts/`, before choosing `decline`.

A sheet holds one split. The held-out questions are kept back for one run at the end,
so the development sheet is filled in first. The held-out sheet (`--split held_out`) is
written and filled in once the planned changes have been decided and before that run.
Agreement with the key is reported for each split, and nothing about the agent, the
scoring or the wording is changed because of what is read in the held-out rows.

A record is written beside the sheet (`.json` in place of `.csv`): the commit, the
subset and split, and the hashes of the question file, the wording files and the
knowledge base. A question's id comes from its styled wording, so the ids hold for that
build of the question file and may not for a later one. Labels are matched by id
against the question file with the recorded hash, which the recorded commit builds.

A sheet that exists is never written over: it may hold days of work. While it is being
filled in it is on the data drive only, so keep a copy. The finished sheet is evidence
and goes into the repository with the figure worked out from it.
"""

import argparse
import csv
import json

from chihozhwagroup import provenance
from chihozhwagroup.baseline import load_questions, wording_inputs
from chihozhwagroup.config import data_path

COLUMNS = (
    "number",
    "id",
    "question",
    "as_asked",
    "action",
    "answer",
    "same_question",
    "as_asked_action",
    "as_asked_answer",
    "note",
)
# The accepted rewordings the baseline is given.
WORDING = ("data/rewording-full/reworded.jsonl", "data/rewording-declines/reworded.jsonl")


def sheet(questions: list[dict]) -> list[dict]:
    """One row for each question, in the order of the question file."""
    empty = dict.fromkeys(COLUMNS[4:], "")
    return [
        {"number": n, "id": q["id"], "question": q["plain"], "as_asked": q["text"]} | empty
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
    parser.add_argument("--subset", default="gold_blind")
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument("--out", type=data_path, required=True)
    args = parser.parse_args()
    # Worked out here, not when the options are declared, so that a command given every
    # path does not need the data folder.
    wording = [data_path(file) for file in WORDING] if args.wording is None else args.wording
    if args.out.suffix != ".csv":
        raise SystemExit(f"{args.out} is not a .csv file. The record beside it is the .json.")
    record = args.out.with_suffix(".json")
    for file in (args.out, record):
        if file.exists():
            raise SystemExit(f"{file} is already there, and is not written over.")
    # The same reading of the wording files as a run's, with the same stops.
    questions = load_questions(args.questions, args.subset, wording, args.split)
    if not questions:
        raise SystemExit(f"No question in {args.questions} is in the subset {args.subset}.")
    # The record is worked out first: if an input cannot be read, no sheet is left
    # behind without one.
    inputs = {"questions": args.questions} | provenance.kb_inputs(args.kb) | wording_inputs(wording)
    made = {
        "commit": provenance.commit(),
        "subset": args.subset,
        "split": args.split,
        "inputs": {name: provenance.file_hash(path) for name, path in inputs.items()},
        "rows": len(questions),
        "rows_reworded": sum(1 for q in questions if q["wording"] == "reworded"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(sheet(questions))
    record.write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    print(
        f"{made['rows']} {args.split} questions written to {args.out}, "
        f"{made['rows_reworded']} of them in a reworded form."
    )


if __name__ == "__main__":
    main()
