"""Count a filled sheet of answer keys checked by hand, and list the keys marked wrong.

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
  row that is not reworded and is marked so is counted apart, with its id (its row
  number for a held-out sheet): there `as_asked` is the question as the generator
  wrote or styled it.
- Every row marked wrong or unsure, with its note, and how far its answer key reaches:
  the questions of each split that have the same answer key in the whole question
  file. Those are counted and never shown, so a held-out question is not read.

The marker saw the key and the facts it came from: the count says how often a key
follows from those facts as the marker reads them. It is not a blind check, which is
what `label_agreement.py` reports. And it cannot catch a key that was built from too
few facts: the facts shown are the ones the key was built from, so a cheaper way of
doing the same thing that those facts leave out is not in view.

A key marked wrong stays as it was built. The questions are not built again: the fault
is stated as a known defect, and a result is given a second time with the questions
left out that the rules of `known_defect_counts.py` mark.

For a held-out sheet the output holds no answer key's value, no question, no wording,
no note and no question's id. The rows marked wrong or unsure are listed by row number,
type of question and the part of the answer key's id before the first colon, and
nothing more: the output is printed and passed around, and the held-out questions are
not read before the held-out run. That holds for `--check` too: a row is named by its
number, and a cell that cannot be read is named by its column and not shown, since
what was typed in the wrong column may be a note or a key's value.

Sheets are counted one at a time. To add the counts up:

    uv run python scripts/gold_key_counts.py --sum data/labels/gold-keys-development-counts.json data/labels/gold-keys-development-2-counts.json

`--sum` takes two or more files of counts written by this script and gives the rows,
the verdicts, the answer keys and the keys marked wrong by the first part of their id,
for each file and added together, in all and for each split. It reads the figures of
each file and, for the keys marked wrong, the first part of the id alone. It gives no
share and no interval: the sheets were marked at different times and are not one
sample. A file that is not a count of this script's, a file given twice, two files of
one name (the sum names each count by its file's name) and two counts of one sheet are
refused.

A count is of its sheet as the sheet was when it was counted. Where the sheet is in
the folder of its count, the sheet's hash is compared with the one the count holds,
and a count of a sheet that has been changed since is refused: the sheet is counted
again first. Only the hash is taken, and nothing of the sheet is read. Where the sheet
is not there nothing can be compared, and the sum says so for that count.

The output is not written over an earlier one, and with `--out` this code and the sheet
both have to be from a commit, so the count can be worked out again. A sum is kept only
where every count it adds was itself made at a commit with nothing changed, each
checked by itself.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import gold_key_sheet as written
import label_agreement as labels
import verdict_agreement as marks

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

BLIND_SPOT = (
    "What this check cannot catch: it asks whether a key follows from the facts it was "
    "built from, and those are the facts the marker was shown. A key built from too few "
    "facts follows from them and is still wrong, where a cheaper way of doing the same "
    "thing rests on a fact the key leaves out. The marker is not asked to look for "
    "that and this count does not, so a key marked right is not shown to be free of it."
)
STAYS_AS_BUILT = (
    "A key marked wrong stays as it was built: the questions are not built again. The "
    "fault is stated as a known defect, and a result is given a second time with the "
    "questions left out that the rules of `known_defect_counts.py` mark. A key marked "
    "wrong that no rule marks is not left out of anything by this count."
)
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
    BLIND_SPOT,
    STAYS_AS_BUILT,
)
HELD_OUT = (
    "This is a held-out sheet. Nothing about the agent, the prompt, the search, the "
    "scoring rule or the wording is changed from these rows before the held-out run, and "
    "a key marked wrong here stays as built, as on any sheet."
)
BY_NUMBER_ALONE = (
    "Because the sheet is held-out, a row marked wrong or unsure is listed by its row "
    "number, its type of question and the part of its answer key's id before the first "
    "colon, and by nothing else. The value of the key, the question, its wording and the "
    "marker's note are not in this output, and no question's id is: where a development "
    "sheet's count lists ids, this one gives row numbers or a count. It is printed and "
    "passed around, and the held-out questions are not read before the held-out run. "
    "The sheet itself holds the rest."
)
# The figures of one count that are added to another's.
ADDED = ("rows", "right", "wrong", "unsure", "answer_keys", "answer_keys_marked_wrong")
SUMMED = (
    (
        "The sheets were marked at different times, each is counted by itself, and the "
        "figures here are those counts added. `each` gives every file's own figures "
        "beside the total."
    ),
    (
        "No share and no interval is given for the sum. The sheets are not one sample: "
        "each holds the rows another left out, a later sheet was marked after the "
        "earlier ones had been counted, and several rows rest on one answer key."
    ),
    (
        "`answer_keys` is the distinct answer keys of a sheet's rows, marked right or "
        "not, and `answer_keys_marked_wrong` the distinct ones marked wrong. Both are "
        "counted within each sheet and added, so a key that two sheets hold is counted "
        "in each: the sum is the most distinct keys there can be."
    ),
    (
        "`wrong_by_answer_key_prefix` counts the rows marked wrong by the part of the "
        "answer key's id before the first colon, which names the kind of key."
    ),
    (
        "The marker saw each answer key and the facts it was worked out from, so a "
        "verdict says whether the key follows from those facts as the marker reads them. "
        "It is not a blind check of the key."
    ),
    (
        "Each count is of its sheet as the sheet was when it was counted. "
        "`sheet_beside_the_count` says, for each, whether the sheet is in the folder of "
        "its count and has the hash the count holds. A count whose sheet has been "
        "changed since is refused. Where the sheet is not there nothing was compared: "
        "such a count may be of the sheet as it was, and not as it is now."
    ),
    BLIND_SPOT,
    STAYS_AS_BUILT,
)
AS_COUNTED = "there, with the hash the count holds"
NOT_COMPARED = "not there, so not compared: the count may be of the sheet as it was"
# The part of an answer key's id before the first colon, in every key the generator
# writes: lower-case words and numbers joined by hyphens.
KIND_OF_KEY = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
FIGURES_ALONE = (
    "Of a count of a held-out sheet only the figures are read, and for a key marked "
    "wrong the first part of its id: nothing else of such a file is opened into this sum."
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


def problems(rows: list[dict], held_out: bool = False) -> list[str]:
    """Cells that cannot be read. For a held-out sheet a row is named by its number alone
    and the cell is not shown."""
    found = marks.problems(rows, held_out)
    for row in rows:
        if labels.tidy(row["asks_something_else"]) not in ("", "yes", "no"):
            found.append(marks.unread(row, "asks_something_else", "yes, no or empty", held_out))
        elif row["asks_something_else"] and not marks.filled(row):
            found.append(
                f"{marks.where(row, held_out)}: asks_something_else is filled in and there "
                "is no verdict"
            )
    return found


def made_from(record: dict) -> dict:
    """The sheet's record without its rows, and for a held-out sheet without any id."""
    told = {name: value for name, value in record.items() if name != "row"}
    if record["split"] == "held_out" and isinstance(told.get("kept_back"), dict):
        kept_back = told["kept_back"]
        told["kept_back"] = {name: value for name, value in kept_back.items() if name != "ids"}
        told["kept_back"]["count"] = len(kept_back.get("ids", []))
    return told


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


def prefix(answer_key: str) -> str:
    """The part of an answer key's id before the first colon: the kind of key it is."""
    return answer_key.split(":", 1)[0]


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
    held_out = record["split"] == "held_out"

    def listed(row: dict) -> dict:
        if held_out:
            # Nothing of the key's value, the question, its wording or the note.
            return {
                "number": row["number"],
                "type": row["type"],
                "answer_key_prefix": prefix(row["answer_key"]),
            }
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
            # A held-out row is named by its number in the sheet, never by its id.
            **(
                {"numbers": [row["number"] for row in as_written_and_marked]}
                if held_out
                else {"ids": [row["id"] for row in as_written_and_marked]}
            ),
        },
        "answer_keys_marked_wrong": len({row["answer_key"] for row in wrong}),
        "to_put_right": {
            "wrong": [listed(row) for row in wrong],
            "unsure": [listed(row) for row in marked("unsure")],
        },
    }


def figures(file: Path) -> tuple[dict, str]:
    """The figures of one file of counts written by this script, and which sheet it counts.

    Only figures are taken, and of a key marked wrong the first part of its id, so that
    a count of a held-out sheet can be added without its rows being read.
    """
    if not file.is_file():
        raise SystemExit(f"{file} is not there.")
    not_a_count = (
        f"{file} is not a count written by this script, so it is not added. Give the "
        "files that `gold_key_counts.py SHEET --out` wrote."
    )
    try:
        held = json.loads(file.read_text(encoding="utf-8"))
        verdicts = held["verdicts"]
        told = {
            "counts": file.name,
            "counts_sha256": file_hash(file),
            "sheet": as_text(held["sheet"]),
            "sheet_sha256": as_text(held["sheet_sha256"]),
            "split": as_text(held["made_from"]["split"]),
            # None where the count was printed outside a checkout.
            "counted_at_commit": as_text(held["counted_at_commit"], or_none=True),
            "rows": held["rows"],
            "right": verdicts.get("right", 0),
            "wrong": verdicts.get("wrong", 0),
            "unsure": verdicts.get("unsure", 0),
            "answer_keys": held["key_right"]["answer_keys"],
            "answer_keys_marked_wrong": held["answer_keys_marked_wrong"],
            "wrong_by_answer_key_prefix": dict(
                sorted(Counter(kind_of(entry) for entry in held["to_put_right"]["wrong"]).items())
            ),
        }
        # The sheet's record without its rows says which sheet was counted, whatever
        # the file of counts is called and whenever the sheet was last marked.
        which = json.dumps(held["made_from"], sort_keys=True)
    except ValueError, KeyError, TypeError, AttributeError:
        raise SystemExit(not_a_count) from None
    whole = all(type(told[name]) is int and told[name] >= 0 for name in ADDED)
    if (
        not whole
        or told["right"] + told["wrong"] + told["unsure"] != told["rows"]
        or sum(told["wrong_by_answer_key_prefix"].values()) != told["wrong"]
        # The sheet is looked for by this name in the folder of the count, and nowhere else.
        or Path(told["sheet"]).name != told["sheet"]
    ):
        raise SystemExit(not_a_count)
    sheet = file.parent / told["sheet"]
    if not sheet.is_file():
        return told | {"sheet_beside_the_count": NOT_COMPARED}, which
    # The hash alone: nothing of the sheet is read.
    if file_hash(sheet) != told["sheet_sha256"]:
        raise SystemExit(
            f"{file.name} is a count of the sheet {told['sheet']} as it was: the sheet "
            "beside it has been changed since it was counted. Count the sheet again and "
            "give that count, so that the sum is of the sheets as they are."
        )
    return told | {"sheet_beside_the_count": AS_COUNTED}, which


def as_text(value: object, or_none: bool = False) -> str | None:
    """A field of a count that is text, as it is. Anything else is not this script's."""
    if value is None and or_none:
        return None
    if not isinstance(value, str) or not value:
        raise TypeError(value)
    return value


def kind_of(entry: dict) -> str:
    """The first part of the id of a key marked wrong, from either form a count lists it in.

    A held-out count gives that part alone and any other the whole id. Both go through
    `prefix`, and what comes out has to have the form of a kind of key, so that nothing
    else a file holds under these names is carried into a sum.
    """
    given = entry["answer_key_prefix"] if "answer_key_prefix" in entry else entry["answer_key"]
    kind = prefix(as_text(given) or "")
    if not KIND_OF_KEY.fullmatch(kind):
        raise ValueError(kind)
    return kind


def total(parts: list[dict]) -> dict:
    by_prefix: Counter = Counter()
    for part in parts:
        by_prefix.update(part["wrong_by_answer_key_prefix"])
    return {
        "sheets": len(parts),
        **{name: sum(part[name] for part in parts) for name in ADDED},
        "wrong_by_answer_key_prefix": dict(sorted(by_prefix.items())),
    }


def summed(files: list[Path]) -> dict:
    """The counts of several sheets, each file's beside the total. Nothing is a share."""
    if len(files) < 2:
        raise SystemExit("--sum adds two or more files of counts: one file is its own count.")
    resolved = [file.resolve() for file in files]
    if len(set(resolved)) != len(resolved):
        raise SystemExit("A file is given to --sum twice. Each count is added once.")
    names = [file.name for file in files]
    shared = sorted({name for name in names if names.count(name) > 1})
    if shared:
        raise SystemExit(
            f"{names.count(shared[0])} of the files given to --sum are called {shared[0]}. "
            "The sum names each count by its file's name, and two of one name could not be "
            "told apart in it: give each file of counts a name of its own."
        )
    parts: list[dict] = []
    counted: list[str] = []
    for file in files:
        told, which = figures(file)
        for earlier, sheet in zip(parts, counted, strict=True):
            if earlier["counts_sha256"] == told["counts_sha256"]:
                raise SystemExit(
                    f"{file.name} and {earlier['counts']} are one file under two names. "
                    "Each count is added once."
                )
            # Two counts of one sheet, such as one from before a mark was changed and
            # one from after: the sheet's rows would be added twice.
            if sheet == which or earlier["sheet"] == told["sheet"]:
                raise SystemExit(
                    f"{file.name} and {earlier['counts']} are both counts of the sheet "
                    f"{told['sheet']}. A sheet is added once: give the latest count of it."
                )
        parts.append(told)
        counted.append(which)
    splits = dict.fromkeys(part["split"] for part in parts)
    return {
        "each": parts,
        "total": total(parts),
        "by_split": {
            split: total([part for part in parts if part["split"] == split]) for split in splits
        },
    }


def add_up(files: list[Path], out: Path | None) -> None:
    at = commit()
    if out and out.exists():
        raise SystemExit(f"{out} is already there, and is not written over.")
    result = summed(files)
    if out:
        # Each count is checked by itself, so one cannot stand in for another.
        for what, found in [
            ("This code", at),
            *((part["counts"], part["counted_at_commit"]) for part in result["each"]),
        ]:
            if marks.not_a_commit({what: [found]}):
                raise SystemExit(
                    f"{what} is not from a commit with nothing changed, so the sum could "
                    "not be worked out again."
                )
    held_out = any(part["split"] == "held_out" for part in result["each"])
    result = {
        "sum_of": [part["counts"] for part in result["each"]],
        "read_with": [*SUMMED, *([FIGURES_ALONE] if held_out else [])],
        "summed_at_commit": at,
    } | result
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("sheet", type=data_path, nargs="?")
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--check", action="store_true", help="look at the sheet only")
    parser.add_argument(
        "--sum",
        type=data_path,
        nargs="+",
        dest="counts",
        metavar="COUNTS",
        help="add up files of counts this script has written, in place of counting a sheet",
    )
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    if args.counts:
        if args.sheet or args.check:
            raise SystemExit(
                "--sum adds counts that are already written: leave the sheet and --check off."
            )
        add_up(args.counts, args.out)
        return
    if args.sheet is None:
        raise SystemExit("Give the sheet to count, or --sum with files of counts to add up.")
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
    held_out = record["split"] == "held_out"
    found = problems(rows, held_out)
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
            *([HELD_OUT, BY_NUMBER_ALONE] if held_out else []),
        ],
        "sheet_sha256": file_hash(args.sheet),
        "made_from": made_from(record),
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
