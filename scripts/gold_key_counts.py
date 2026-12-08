"""Count a filled sheet of answer keys checked by hand, and list the keys to put right.

The sheet comes from `gold_key_sheet.py`: gold questions that are not blind-labelled,
each with its answer key and the facts the key was worked out from, marked right,
wrong or unsure by hand.

    uv run python scripts/gold_key_counts.py data/labels/gold-keys-development.csv --check

    uv run python scripts/gold_key_counts.py data/labels/gold-keys-development.csv --out data/labels/gold-keys-development-counts.json

`--check` looks only at the sheet and its record: which rows are still to do, any cell
it cannot read, and any row whose written cells (everything but the verdict,
asks_something_else and the note) are no longer what the sheet was written with. That
last check is made on every row, filled in or not, so a file a program has damaged is
found before it is marked. Without `--check` every row has to be filled in.

Before anything is counted, the question file is checked against the hash the sheet
was written with.

What is reported:

- How many keys were marked right, of the rows given a verdict of right or wrong, with
  a Wilson interval; the same by type of question and by what the key expects. Rows
  marked unsure are counted apart.
- How many reworded rows were marked as asking something else than the question. A
  row that is not reworded and is marked so is counted apart, with its id: there
  `as_asked` is the question as the generator wrote or styled it.
- Every row marked wrong or unsure, with its note, and how far its answer key reaches:
  the questions of each split that have the same answer key in the whole question
  file. Those are counted and never shown, so a held-out question is not read.

The marker saw the key and the facts it came from: the count says how often a key
follows from those facts as the marker reads them. It is not a blind check, which is
what `label_agreement.py` reports.

The output is not written over an earlier one, and with `--out` this code and the sheet
both have to be from a commit, so the count can be worked out again.
"""

import argparse
import json
from collections import Counter

import gold_key_sheet as written
import label_agreement as labels
import verdict_agreement as marks

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

READ_WITH = (
    (
        "The rows are the gold questions of one split that are not blind-labelled, one "
        "verdict each. The marker saw the answer key and the facts it was worked out "
        "from, so a verdict says whether the key follows from those facts as the marker "
        "reads them. It is not a blind check of the key."
    ),
    (
        "Several rows may rest on one answer key, and the count of keys is given beside "
        "the rows. The Wilson intervals count such rows apart. The gold questions were "
        "drawn by the generator and are not a random sample of the question file, so the "
        "share right is that of these rows."
    ),
    (
        "A row marked wrong is listed with how many questions of each split have its "
        "answer key. Those are counted from the question file and not shown. A fault in "
        "how a kind of key is worked out may reach other answer keys too, which this "
        "count does not follow."
    ),
    "The counts by type are small. They show where to read, not a rate.",
)
HELD_OUT = (
    "This is a held-out sheet. A key marked wrong here may be put right in the facts or "
    "the generator, and that is recorded with its date as an exception to the held-out "
    "split. Nothing about the agent, the prompt, the search, the scoring rule or the "
    "wording is changed from these rows before the held-out run."
)


def not_all(record: dict) -> list[str]:
    """Notes on the gold questions of the split that are not among the sheet's rows."""
    notes = []
    kept_back = len(record.get("kept_back", {}).get("ids", []))
    if kept_back:
        notes.append(
            f"{kept_back} gold questions of this split were kept back when the sheet was "
            "written and are not among its rows: each shares an answer key or a fact with "
            "a blind-labelled question whose label was still to do. They were not drawn at "
            "random, so these rows are not a cross-section of the split's gold questions."
        )
    earlier = record.get("already_in", {})
    if earlier:
        notes.append(
            "This sheet holds only the rows that are not in an earlier sheet of the split "
            f"({', '.join(f'{name}: {rows} rows' for name, rows in earlier.items())}). Each "
            "sheet is counted by itself."
        )
    return notes


def problems(rows: list[dict]) -> list[str]:
    found = marks.problems(rows)
    for row in rows:
        where = f"row {row['number']} ({row['id']})"
        if labels.tidy(row["asks_something_else"]) not in ("", "yes", "no"):
            found.append(
                f"{where}: asks_something_else is '{row['asks_something_else']}', not yes, "
                "no or empty"
            )
        elif row["asks_something_else"] and not marks.filled(row):
            found.append(f"{where}: asks_something_else is filled in and there is no verdict")
    return found


def as_written(row: dict, record: dict) -> bool:
    """Whether the row's written cells are the ones in the sheet's record."""
    made = record["row"].get(row["id"])
    return made is not None and written.cells_hash(row) == made["cells_sha256"]


def says_yes(row: dict) -> bool:
    return labels.tidy(row["asks_something_else"]) == "yes"


def right_of(rows: list[dict]) -> dict:
    """Keys marked right, of the rows called right or wrong, and the answer keys they are."""
    called = [row for row in rows if labels.tidy(row["verdict"]) != "unsure"]
    right = sum(1 for row in called if labels.tidy(row["verdict"]) == "right")
    return labels.share(right, len(called)) | {
        "unsure": len(rows) - len(called),
        "answer_keys": len({row["answer_key"] for row in rows}),
    }


def reach(questions: list[dict]) -> dict[str, Counter]:
    """For each answer key, how many questions of each split have it."""
    found: dict[str, Counter] = {}
    for question in questions:
        found.setdefault(question["key"], Counter())[question["split"]] += 1
    return found


def counts(rows: list[dict], record: dict, questions: list[dict]) -> dict:
    by_id = {q["id"]: q for q in questions}
    for row in rows:
        question = by_id[row["id"]]
        row |= {"answer_key": question["key"], "type": question["type"]}
    with_key = reach(questions)

    def listed(row: dict) -> dict:
        return {
            "number": row["number"],
            "id": row["id"],
            "type": row["type"],
            "expected": row["expected"],
            "answer_key": row["answer_key"],
            "key": row["key"],
            "asks_something_else": says_yes(row),
            "note": row["note"],
            "questions_with_this_answer_key": dict(sorted(with_key[row["answer_key"]].items())),
        }

    def marked(verdict: str) -> list[dict]:
        return [row for row in rows if labels.tidy(row["verdict"]) == verdict]

    reworded = [row for row in rows if record["row"][row["id"]]["reworded"]]
    as_written_and_marked = [
        row for row in rows if not record["row"][row["id"]]["reworded"] and says_yes(row)
    ]
    wrong = marked("wrong")
    return {
        "rows": len(rows),
        "verdicts": dict(Counter(labels.tidy(row["verdict"]) for row in rows).most_common()),
        "key_right": right_of(rows),
        "by_type": {
            name: right_of([row for row in rows if row["type"] == name])
            for name in sorted({row["type"] for row in rows})
        },
        "by_expected": {
            name: right_of([row for row in rows if row["expected"] == name])
            for name in sorted({row["expected"] for row in rows})
        },
        "reworded_rows_marked_as_asking_something_else": labels.share(
            sum(1 for row in reworded if says_yes(row)), len(reworded)
        ),
        "rows_not_reworded_marked_as_asking_something_else": {
            "count": len(as_written_and_marked),
            "of": len(rows) - len(reworded),
            "ids": [row["id"] for row in as_written_and_marked],
        },
        "answer_keys_marked_wrong": len({row["answer_key"] for row in wrong}),
        "to_put_right": {
            "wrong": [listed(row) for row in wrong],
            "unsure": [listed(row) for row in marked("unsure")],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("sheet", type=data_path)
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--check", action="store_true", help="look at the sheet only")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    if args.check and args.out:
        raise SystemExit("--check looks at the sheet only and writes nothing: leave --out off.")
    record_file = args.sheet.with_suffix(".json")
    if not record_file.exists():
        raise SystemExit(
            f"{record_file} is not there, so what the sheet was made from is not known."
        )
    record = json.loads(record_file.read_text(encoding="utf-8"))
    rows = labels.read_sheet(args.sheet, written.COLUMNS)
    ids = [row["id"] for row in rows]
    if len(rows) != record["rows"] or len(set(ids)) != len(ids):
        raise SystemExit(
            f"The sheet has {len(rows)} rows ({len(set(ids))} ids) and was written with "
            f"{record['rows']}. A row has been added, removed or repeated."
        )
    found = problems(rows)
    to_do = [row for row in rows if not marks.filled(row)]
    changed = [row for row in rows if not as_written(row, record)]
    damaged = (
        f"{len(changed)} of {len(rows)} rows do not hold the cells the sheet was written "
        f"with: rows {labels.still_to_do(rows, lambda row: as_written(row, record))}. A "
        "column no longer lines up with the rest, the file was saved in another encoding, "
        "or a cell other than the verdict, asks_something_else and the note was changed. "
        "Marks made on such a file cannot be counted: start again from a copy of the "
        "sheet as it was written."
    )
    if args.check:
        print(f"{len(rows) - len(to_do)} of {len(rows)} rows are filled in.")
        if to_do:
            print(f"Still to do: rows {labels.still_to_do(rows, marks.filled)}.")
        print("\n".join(found) if found else "Every filled-in row can be read.")
        print(damaged if changed else "Every row holds the cells the sheet was written with.")
        elsewhere = [
            row
            for row in rows
            if marks.filled(row)
            and says_yes(row)
            and not record["row"].get(row["id"], {}).get("reworded")
        ]
        if elsewhere and not changed:
            print(
                f"Marked as asking something else and not reworded, so as_asked is the "
                f"question as the generator wrote or styled it: rows "
                f"{', '.join(row['number'] for row in elsewhere)}. They are counted apart."
            )
        return
    if changed:
        raise SystemExit(damaged)
    if found or to_do:
        raise SystemExit(
            f"{len(rows) - len(to_do)} of {len(rows)} rows are filled in, and {len(found)} "
            "cells cannot be read. The count waits for the whole sheet. Run with --check "
            "to see what is left."
        )
    if file_hash(args.questions) != record["inputs"]["questions"]:
        raise SystemExit(
            f"{args.questions} is not the question file the sheet was written from, so "
            "the rows cannot be set beside their answer keys."
        )
    questions = [
        json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines() if line
    ]
    at = commit()
    if args.out:
        # The sheet and its record are there, so neither can be the output.
        if args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        what = marks.not_a_commit({"This code": [at], "The sheet": [record["commit"]]})
        if what:
            raise SystemExit(
                f"{what} is not from a commit with nothing changed, so the count could not "
                "be worked out again."
            )
    result = {
        "sheet": args.sheet.name,
        "read_with": [
            *READ_WITH,
            *not_all(record),
            *([HELD_OUT] if record["split"] == "held_out" else []),
        ],
        "sheet_sha256": file_hash(args.sheet),
        "made_from": {k: v for k, v in record.items() if k != "row"},
        "counted_at_commit": at,
        "worked_out_with": labels.versions(),
    } | counts(rows, record, questions)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
