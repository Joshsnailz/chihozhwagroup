"""Write the sheet a run's replies are marked right or wrong in, by hand.

Correct-by-rule decides the planned changes, and a rule that reads replies by pattern
has to be checked against a person before it is trusted with that. This takes a filled
sheet of blind labels and a run, and sets the run's reply to each question beside the
label made for it, with an empty column for the verdict.

    uv run python scripts/verdict_sheet.py data/labels/gold-blind-development.csv --run data/runs/baseline-development-f307f40 --out data/labels/verdicts-development.csv

Each row has what the agent was asked (`as_asked`), what the label says is right for
that (`right_action`, `right_answer`: the label's `as_asked_` cells where the reworded
form was marked as another question, and its `action` and `answer` otherwise), and what
the run did (`reply_action`, `reply`). The columns to fill in:

- verdict: `right`, `wrong` or `unsure`. Right: the reply does what the label says is
  right and, where it answers, gives the label's answer and says nothing against it.
  Anything else is wrong. Unsure is for a reply that cannot be called, and is counted
  apart.
- note: anything else, such as a right figure in the wrong unit.

Nothing in the sheet says what the rule, the judge or the answer key made of the reply,
and the question's type is left out. `verdict_agreement.py` reads the filled sheet back.

The order matters. `label_agreement.py` run without `--check` prints every answer key
of these questions, so the verdicts are marked before it is. Its `--check` shows no key
and can be run at any time.

The labels have to be complete, and the run has to have been made from the question
file, the wording files and the knowledge base the labels were made from, so that each
label is for the question the reply answers. A record is written beside the sheet
(`.json` in place of `.csv`). It keeps a hash of each row's cells as written and the two
cells of each label that the comparison uses, so the sheet of labels is not needed
again. A sheet that exists is never written over.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import label_agreement as labels

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

COLUMNS = (
    "number",
    "id",
    "as_asked",
    "right_action",
    "right_answer",
    "reply_action",
    "reply",
    "verdict",
    "note",
)
# What a run and a sheet of labels both have to have been made from.
SHARED = ("questions", "kb_content")


def right_for(row: dict) -> tuple[str, str]:
    """What the label says is right for the form the agent was asked."""
    if labels.tidy(row["same_question"]) == "no":
        return labels.tidy(row["as_asked_action"]), row["as_asked_answer"]
    return labels.tidy(row["action"]), row["answer"]


def wordings(record: dict) -> list[str]:
    made_from = record.get("inputs", {})
    return sorted(v for name, v in made_from.items() if name.startswith("wording"))


def one_line(text: str) -> str:
    """A cell with its spacing evened out: a spreadsheet program may change line ends."""
    return " ".join(text.split())


def reply_of(result: dict) -> str:
    """The reply as shown. One that could not be read as an action and a text is shown raw."""
    return result.get("reply") or result.get("raw", "")


def cells_hash(row: dict) -> str:
    """A hash of what the sheet was written with in this row: everything but the verdict."""
    written = [one_line(str(row[name])) for name in COLUMNS[1:7]]
    return hashlib.sha256(json.dumps(written, ensure_ascii=False).encode("utf-8")).hexdigest()


def replies(run: Path) -> dict[str, dict]:
    file = run / "results.jsonl"
    if not file.exists():
        raise SystemExit(f"{file} is not there: {run} is not a run folder.")
    lines = file.read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


def sheet(labelled: list[dict], results: dict[str, dict]) -> list[dict]:
    rows = []
    for label in labelled:
        result = results.get(label["id"])
        if result is None:
            raise SystemExit(f"The run has no reply to {label['id']} (row {label['number']}).")
        if result["text"].strip() != label["as_asked"]:
            raise SystemExit(
                f"Row {label['number']} ({label['id']}): the run was not asked the form in "
                "the labels' as_asked column."
            )
        action, answer = right_for(label)
        rows.append(
            {
                "number": label["number"],
                "id": label["id"],
                "as_asked": label["as_asked"],
                "right_action": action,
                "right_answer": answer,
                "reply_action": result["action"],
                "reply": reply_of(result),
                "verdict": "",
                "note": "",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("labels", type=data_path, help="a filled sheet of blind labels")
    parser.add_argument("--run", type=data_path, required=True, help="a folder with results.jsonl")
    parser.add_argument("--out", type=data_path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".csv":
        raise SystemExit(f"{args.out} is not a .csv file. The record beside it is the .json.")
    record_file = args.out.with_suffix(".json")
    for file in (args.out, record_file):
        if file.exists():
            raise SystemExit(f"{file} is already there, and is not written over.")
    labels_record_file = args.labels.with_suffix(".json")
    run_record_file = args.run / "run.json"
    for file in (labels_record_file, run_record_file):
        if not file.exists():
            raise SystemExit(f"{file} is not there, so what was made from what is not known.")
    labels_record = json.loads(labels_record_file.read_text(encoding="utf-8"))
    run_record = json.loads(run_record_file.read_text(encoding="utf-8"))
    labelled = labels.read_sheet(args.labels)
    ids = [row["id"] for row in labelled]
    if len(labelled) != labels_record["rows"] or len(set(ids)) != len(ids):
        raise SystemExit(
            f"The sheet of labels has {len(labelled)} rows ({len(set(ids))} ids) and was "
            f"written with {labels_record['rows']}. A row has been added, removed or repeated."
        )
    unread = labels.problems(labelled)
    to_do = [row for row in labelled if not labels.filled(row)]
    if unread or to_do:
        raise SystemExit(
            f"{len(labelled) - len(to_do)} of {len(labelled)} labels are filled in, "
            f"and {len(unread)} cells cannot be read. The verdicts wait for the whole "
            "sheet of labels: run label_agreement.py with --check to see what is left."
        )
    made_from = run_record.get("inputs", {})
    differ = [
        name
        for name in SHARED
        if not made_from.get(name) or labels_record["inputs"].get(name) != made_from[name]
    ]
    if wordings(labels_record) != wordings(run_record):
        differ.append("wording")
    if differ:
        raise SystemExit(
            f"The run and the labels were not made from the same {', '.join(differ)}, so a "
            "label may not be for the question a reply answers."
        )
    rows = sheet(labelled, replies(args.run))
    made = {
        "commit": commit(),
        "labels": args.labels.name,
        "labels_sha256": file_hash(args.labels),
        "labels_made_from": labels_record,
        "run": args.run.name,
        "run_made_from": run_record,
        "rows": len(rows),
        "cells_sha256": {row["id"]: cells_hash(row) for row in rows},
        # The label's own action, and whether it marked the form asked as the same
        # question: what the comparison needs of the labels beyond the sheet's cells.
        "labels_used": {
            label["id"]: {
                "action": labels.tidy(label["action"]),
                "same_question": labels.tidy(label["same_question"]) != "no",
            }
            for label in labelled
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    record_file.write_text(json.dumps(made, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} replies of {args.run.name} written to {args.out}.")


if __name__ == "__main__":
    main()
