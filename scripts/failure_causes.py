"""Give each reply marked wrong by hand one cause, and count the causes.

A share of wrong replies says how often the agent fails. It does not say where: in the
search, in the model's reading of what the search showed, or in the question it was
given. This takes a filled sheet of verdicts (`verdict_sheet.py`) and the run it was
made from, and writes a second sheet with one row for each reply marked wrong and an
empty column for its cause.

    uv run python scripts/failure_causes.py data/labels/verdicts-development.csv --run data/runs/baseline-development-f307f40 --sheet data/labels/failure-causes-development.csv

Each row has what the verdict sheet had (the form asked, what the label says is right,
the reply, the note written with the verdict) and two things worked out from the run:

- facts_shown: `yes` when the documents the run showed state every fact the answer key
  needs, `no` when one is missing, and empty for a question whose key has no answer to
  find. It is the run's own measure, so for a run that shows sections it is an upper
  bound. It is worked out for the question as written, so for a rewording that asks
  something else it is about the wrong question.
- out_of_date_shown: how many of the documents shown are out-of-date copies.

The column to fill in is `cause`, with one of the names below. Where two apply, the
one earlier in this list is taken, so that a row has one cause and the counts add up:

- question-changed: the rewording asks something other than the question as written,
  and the reply fails on what changed.
- document-defect: the documents shown state the matter wrongly or misleadingly, and
  the reply follows them. The note says what.
- out-of-date-value: the reply gives a value from an out-of-date copy, where the
  documents shown let a reader tell which copy is current. Where they do not (the
  current page has no date and the out-of-date one has), it is a document-defect.
- handed-off-a-decline, answered-a-decline: nothing in the company's information
  answers this, and the reply hands off, or answers, where it should decline.
- not-handed-off: this is for a person, and the reply answers or declines.
- missed-handed-off, missed-declined, missed-answered: the search did not show the
  facts, and the reply hands off, declines, or answers anyway (wrongly, or in part).
- shown-not-answered: the facts were shown, and the reply declines or hands off.
- shown-misread: the facts were shown, and the answer is wrong.
- other: none of these, such as a reply that could not be read. The note says what.

`--check` reads the sheet back and says what is left and which causes do not fit their
row: a `missed-` cause needs facts_shown `no` and the reply's action in its name, a
`shown-` cause needs `yes` and a reply that answers or does not, out-of-date-value
needs an out-of-date copy among the documents shown and a reply that answers,
question-changed needs a label that marked the form asked as another question, the two
decline causes and not-handed-off need that label and that reply, and document-defect
and other need a note. These checks catch a cause that contradicts the run. They do not
show a cause is right: that is a reading of the reply.

    uv run python scripts/failure_causes.py data/labels/verdicts-development.csv --run data/runs/baseline-development-f307f40 --sheet data/labels/failure-causes-development.csv --out data/labels/failure-causes-development-counts.json

With `--out` every row has to have a cause that fits, and the counts are written: by
cause and by where the failure lies (search, model, question, documents, other), each
with a Wilson interval over the replies marked wrong. Beside them, with no reading in
it: how many replies of the whole verdict sheet were marked wrong where the facts were
shown, where they were not and where none were needed, and how many of the wrong ones
are on a rewording marked as another question. The knowledge base has to be the
one the run searched. A sheet or an output that exists is never written over, and the
code has to be a commit, so the counts can be worked out again.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import label_agreement as labels
import verdict_agreement as verdicts
import verdict_sheet as written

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
    "verdict_note",
    "facts_shown",
    "out_of_date_shown",
    "cause",
    "cause_note",
)
# What the sheet is written with: everything but the cause and its note.
WRITTEN = COLUMNS[:10]
# Each cause, and where the failure lies. The order is the order of precedence.
CAUSES = {
    "question-changed": "question",
    "document-defect": "documents",
    "out-of-date-value": "model",
    "handed-off-a-decline": "model",
    "answered-a-decline": "model",
    "not-handed-off": "model",
    "missed-handed-off": "search",
    "missed-declined": "search",
    "missed-answered": "search",
    "shown-not-answered": "model",
    "shown-misread": "model",
    "other": "other",
}
MISSED = {
    "missed-handed-off": "hand_off",
    "missed-declined": "decline",
    "missed-answered": "answer",
}
# A cause that rests on whether the facts were shown.
BY_FACTS = (*MISSED, "shown-not-answered", "shown-misread")
NEEDS_A_NOTE = ("document-defect", "other")
READ_WITH = (
    (
        "The rows are the replies marked wrong by hand among the blind-labelled "
        "questions of one split, for one run. The counts say where these failures lie. "
        "They are not rates for the whole question set, and with this few rows the "
        "intervals are wide."
    ),
    (
        "A cause is one reading of a reply, and a row has one: where two apply, the one "
        "earlier in the list of causes is taken. The checks against the run catch a "
        "cause that contradicts it. They do not show that a cause is right."
    ),
    (
        "Whether the facts were shown is the run's own measure, worked out for the "
        "question as written from the answer key's list of facts. A 'search' cause says "
        "the right answer was out of reach from what the run's search showed for the "
        "wording asked, and that no cause earlier in the order applied. It does not say "
        "the reply then did what its prompt asks, nor that the model would have "
        "answered rightly had the facts been shown, so it is not the share a better "
        "search would recover. Rows given such a cause though the label marked the "
        "form asked as another question are listed apart as well: they stay in the "
        "counts by cause and by where."
    ),
    (
        "An out-of-date copy among the documents is there on purpose, as it is for the "
        "agent. Giving its value is counted as the model's failure where the documents "
        "shown let a reader tell which copy is current, and as a defect of the documents "
        "where they do not."
    ),
    (
        "marked_wrong_by_facts_shown is apart from the causes and has no reading in it. "
        "It is over every row of the verdict sheet, not the wrong ones alone: a verdict "
        "of unsure counts as not wrong, and rows on a rewording marked as another "
        "question are included, though for them the facts shown are those of the "
        "question as written."
    ),
)
HELD_OUT = (
    "This is a held-out sheet. The causes are a record: nothing about the agent, the "
    "scoring, the keys or the wording is changed from them before the held-out run."
)


def named(cell: str) -> str:
    """A cause as typed, in the form it is listed in: "Out of date value"."""
    return labels.tidy(cell).replace("_", "-")


def facts_shown(result: dict) -> str:
    shown = result.get("all_needs_retrieved")
    return "" if shown is None else ("yes" if shown else "no")


def out_of_date(result: dict, status: dict[str, str]) -> int:
    """How many of the documents shown are not the current copy."""
    unlisted = [path for path in result.get("retrieved", []) if path not in status]
    if unlisted:
        raise SystemExit(
            f"The knowledge base's manifest does not list {unlisted[0]}, which the run "
            f"showed for {result['id']}."
        )
    return sum(1 for path in result.get("retrieved", []) if status[path] != "current")


def statuses(kb: Path, searched: str | None) -> tuple[dict[str, str], str]:
    """Each document's path and whether it is the current copy, and the manifest's hash.

    For analysis only: nothing that searches reads the manifest."""
    file = kb / "manifest.jsonl"
    if not file.exists():
        raise SystemExit(f"{file} is not there.")
    found = file_hash(file)
    if not searched:
        raise SystemExit(
            "The verdict sheet's record does not say which knowledge base the run searched."
        )
    if found != searched:
        raise SystemExit(f"{kb} is not the knowledge base the run searched.")
    lines = file.read_text(encoding="utf-8").splitlines()
    records = map(json.loads, filter(None, lines))
    return {record["path"]: record["status"] for record in records}, found


def sheet(marked: list[dict], results: dict[str, dict], status: dict[str, str]) -> list[dict]:
    """One row for each reply marked wrong, in the order of the verdict sheet."""
    rows = []
    for row in marked:
        if labels.tidy(row["verdict"]) != "wrong":
            continue
        result = results[row["id"]]
        rows.append(
            {name: row[name] for name in COLUMNS[:7]}
            | {
                "verdict_note": row["note"],
                "facts_shown": facts_shown(result),
                "out_of_date_shown": str(out_of_date(result, status)),
                "cause": "",
                "cause_note": "",
            }
        )
    return rows


def wrong_by_facts_shown(marked: list[dict], results: dict[str, dict]) -> dict:
    """Over every verdict row, with no reading in it: marked wrong, by whether the
    documents the run showed state the facts the key needs."""
    table = {}
    for name in ("yes", "no", ""):
        group = [row for row in marked if facts_shown(results[row["id"]]) == name]
        wrong = sum(1 for row in group if labels.tidy(row["verdict"]) == "wrong")
        table[name or "none needed"] = labels.share(wrong, len(group))
    return table


def filled(row: dict) -> bool:
    return bool(row["cause"])


def misfit(row: dict, same_question: bool) -> str | None:
    """Why this row's cause contradicts the run or the label, if it does."""
    cause = named(row["cause"])
    if cause not in CAUSES:
        return f"cause is '{row['cause']}', not one of {', '.join(CAUSES)}"
    right, reply, shown = row["right_action"], row["reply_action"], row["facts_shown"]
    if cause in NEEDS_A_NOTE and not row["cause_note"]:
        return f"{cause} needs a cause_note that says what"
    if cause in MISSED and (shown != "no" or reply != MISSED[cause]):
        return f"{cause} needs facts_shown no and a reply of {MISSED[cause]}"
    if cause == "shown-not-answered" and (shown != "yes" or reply not in ("decline", "hand_off")):
        return "shown-not-answered needs facts_shown yes and a reply that declines or hands off"
    if cause == "shown-misread" and (shown != "yes" or reply != "answer"):
        return "shown-misread needs facts_shown yes and a reply that answers"
    if cause == "out-of-date-value" and (row["out_of_date_shown"] == "0" or reply != "answer"):
        return "out-of-date-value needs an out-of-date copy shown and a reply that answers"
    if cause == "question-changed" and same_question:
        return "question-changed needs a label that marked the form asked as another question"
    if cause == "handed-off-a-decline" and (right, reply) != ("decline", "hand_off"):
        return "handed-off-a-decline needs a label of decline and a reply that hands off"
    if cause == "answered-a-decline" and (right, reply) != ("decline", "answer"):
        return "answered-a-decline needs a label of decline and a reply that answers"
    if cause == "not-handed-off" and (right != "hand_off" or reply == "hand_off"):
        return "not-handed-off needs a label of hand_off and a reply that does not hand off"
    return None


def problems(rows: list[dict], same_question: dict[str, bool]) -> list[str]:
    found = []
    for row in rows:
        where = f"row {row['number']} ({row['id']})"
        if not filled(row):
            if row["cause_note"]:
                found.append(f"{where}: there is a note and no cause")
            continue
        why = misfit(row, same_question[row["id"]])
        if why:
            found.append(f"{where}: {why}")
    return found


def counts(rows: list[dict], same_question: dict[str, bool]) -> dict:
    """The causes counted, each with a Wilson interval over the replies marked wrong."""
    causes = Counter(named(row["cause"]) for row in rows)
    where: Counter[str] = Counter()
    for cause, count in causes.items():
        where[CAUSES[cause]] += count
    table = Counter((row["facts_shown"] or "none needed", row["reply_action"]) for row in rows)
    another = [
        row["number"]
        for row in rows
        if named(row["cause"]) in BY_FACTS and not same_question[row["id"]]
    ]
    return {
        "marked_wrong": len(rows),
        "by_where": {
            name: labels.share(where[name], len(rows)) for name in dict.fromkeys(CAUSES.values())
        },
        "by_cause": {
            cause: {"where": CAUSES[cause]} | labels.share(causes[cause], len(rows))
            for cause in CAUSES
        },
        "facts_shown_then_reply": {
            f"{shown}>{reply}": count for (shown, reply), count in sorted(table.items())
        },
        # A cause resting on facts_shown, where facts_shown is about the question as
        # written and the label says another question was asked.
        "by_facts_though_another_question": {"count": len(another), "rows": another},
        # Whatever the cause given: the label says these replies were to another question.
        "on_a_rewording_marked_as_another_question": sum(
            1 for row in rows if not same_question[row["id"]]
        ),
        "rows": [
            {
                "number": row["number"],
                "id": row["id"],
                "cause": named(row["cause"]),
                "note": row["cause_note"],
            }
            for row in rows
        ],
    }


def verdict_rows(sheet_file: Path, run: Path) -> tuple[list[dict], dict, dict[str, dict]]:
    """The filled verdict sheet, its record and the run's rows, checked against each other."""
    record_file = sheet_file.with_suffix(".json")
    if not record_file.exists():
        raise SystemExit(
            f"{record_file} is not there, so what the sheet was made from is not known."
        )
    record = json.loads(record_file.read_text(encoding="utf-8"))
    if run.name != record["run"]:
        raise SystemExit(f"Give --run the folder the verdicts were made from: {record['run']}.")
    marked = labels.read_sheet(sheet_file, written.COLUMNS)
    if len(marked) != record["rows"] or len({row["id"] for row in marked}) != len(marked):
        raise SystemExit(
            f"{sheet_file} no longer has the {record['rows']} rows it was written with."
        )
    to_do = [row for row in marked if not verdicts.filled(row)]
    if to_do or verdicts.problems(marked):
        raise SystemExit(
            "The verdicts are not all filled in and readable. The causes wait for them."
        )
    results = written.replies(run)
    for row in marked:
        where = f"Row {row['number']} ({row['id']})"
        if written.cells_hash(row) != record["cells_sha256"].get(row["id"]):
            raise SystemExit(
                f"{where}: the verdict sheet's cells are not the ones it was written with."
            )
        result = results.get(row["id"], {})
        if result.get("action") != row["reply_action"] or written.one_line(
            written.reply_of(result)
        ) != written.one_line(row["reply"]):
            raise SystemExit(f"{where}: the run no longer holds the reply that was marked.")
    return marked, record, results


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("verdicts", type=data_path, help="a filled sheet of verdicts")
    parser.add_argument("--run", type=data_path, required=True, help="the run it was made from")
    parser.add_argument("--kb", type=data_path, default="data/kb")
    parser.add_argument("--sheet", type=data_path, required=True, help="the sheet of causes")
    parser.add_argument(
        "--check", action="store_true", help="say what is left and what does not fit; write nothing"
    )
    parser.add_argument("--out", type=data_path, help="write the counts here")
    args = parser.parse_args()
    if args.sheet.suffix != ".csv":
        raise SystemExit(f"{args.sheet} is not a .csv file.")
    if args.check and args.out:
        raise SystemExit("Give --check or --out, not both: --check writes nothing.")
    marked, record, results = verdict_rows(args.verdicts, args.run)
    status, kb_hash = statuses(args.kb, record.get("run_made_from", {}).get("inputs", {}).get("kb"))
    expected = sheet(marked, results, status)
    if not expected:
        raise SystemExit(
            f"No reply is marked wrong in {args.verdicts}, so there is nothing to give a cause to."
        )
    if not args.sheet.exists():
        if args.check or args.out:
            raise SystemExit(
                f"{args.sheet} is not there. Run without --check and --out to write it."
            )
        args.sheet.parent.mkdir(parents=True, exist_ok=True)
        with args.sheet.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(expected)
        print(f"{len(expected)} replies marked wrong written to {args.sheet}.")
        return
    rows = labels.read_sheet(args.sheet, COLUMNS)
    if len(rows) != len(expected):
        raise SystemExit(
            f"{args.sheet} has {len(rows)} rows and the verdicts mark {len(expected)} "
            "replies wrong."
        )
    for row, was in zip(rows, expected, strict=True):
        if [written.one_line(row[name]) for name in WRITTEN] != [
            written.one_line(was[name]) for name in WRITTEN
        ]:
            raise SystemExit(
                f"Row {row['number']} ({row['id']}): the cells are not the ones the verdicts "
                "and the run give. A column no longer lines up, or a cell other than the "
                "cause and its note was changed."
            )
    same_question = {i: used["same_question"] for i, used in record["labels_used"].items()}
    found = problems(rows, same_question)
    to_do = [row for row in rows if not filled(row)]
    if not args.out:
        print(f"{len(rows) - len(to_do)} of {len(rows)} rows have a cause.")
        if to_do:
            print(f"Still to do: rows {labels.still_to_do(rows, filled)}.")
        print("\n".join(found) if found else "Every cause given fits its row.")
        return
    if found or to_do:
        raise SystemExit(
            f"{len(rows) - len(to_do)} of {len(rows)} rows have a cause, and {len(found)} do "
            "not fit their row. Run with --check to see which."
        )
    if args.out.exists():
        raise SystemExit(f"{args.out} is already there, and is not written over.")
    at = commit()
    if at is None or at.endswith("-changed"):
        raise SystemExit(
            "This code is not a commit with nothing changed, so the counts could not be "
            "worked out again."
        )
    held_out = record["labels_made_from"]["split"] == "held_out"
    result = {
        "sheet": args.sheet.name,
        "sheet_sha256": file_hash(args.sheet),
        "verdicts": args.verdicts.name,
        "verdicts_sha256": file_hash(args.verdicts),
        "run": record["run"],
        "kb_sha256": kb_hash,
        "split": record["labels_made_from"]["split"],
        "counted_at_commit": at,
        "worked_out_with": labels.versions(),
        "read_with": [*READ_WITH, *([HELD_OUT] if held_out else [])],
        "verdict_rows": len(marked),
        "verdicts_given": dict(Counter(labels.tidy(row["verdict"]) for row in marked)),
        "marked_wrong_by_facts_shown": wrong_by_facts_shown(marked, results),
    } | counts(rows, same_question)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shown = {k: v for k, v in result.items() if k != "rows"}
    print(json.dumps(shown, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
