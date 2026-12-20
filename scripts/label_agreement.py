"""Compare a filled sheet of blind labels with the answer keys.

The sheet comes from `labelling_sheet.py` and is filled in by hand without sight of the
keys. This reads it back, matches each row to its question, and sets the labels beside
the keys.

    uv run python scripts/label_agreement.py data/labels/gold-blind-development.csv --check

    uv run python scripts/label_agreement.py data/labels/gold-blind-development.csv --out data/labels/gold-blind-development-agreement.json

`--check` looks only at the sheet: which rows are still to do, and any cell it cannot
read. It opens no key, so it is safe to run part way through. Without it every row has
to be filled in, because the output shows keys. For the same reason it is run without
`--check` only after the verdicts on a run's replies to these questions have been
marked (`verdict_sheet.py`): those are to be marked against the label alone.

Before a key is shown the sheet is matched against the question file it was made from:
the file's hash is the one in the record beside the sheet, the sheet's ids are exactly
that file's questions of the record's subset and split, and each row's question is the
text of its id. A sheet whose id column has been sorted or pasted apart from the rest
is refused.

What is reported, and what it does and does not show:

- Action: how often the label's action is the key's, with a Wilson interval, the table
  of one against the other, and Cohen's kappa with a bootstrap interval over rows. This
  is the agreement figure. It covers the action only.
- Answer: every row where both say `answer` is listed with the label beside the key, to
  be read by hand. Each carries what the scoring rule makes of the pair. The rule is the
  one the baseline is scored with. It has not been checked against a person, and it
  errs both ways: it finds the key's value in "12 months, not 24 months", and misses a
  right answer in other words. So its counts sort the rows for reading. They are not an
  agreement rate, and they validate neither the rule nor the keys.
- Hand-off: the team named by the label beside the key's. They are not compared.
- Wording: of the rows a model reworded, how many were marked as no longer asking the
  same thing, with what the label says is right for them. Rows asked in the generator's
  own styled wording are counted apart.

For a held-out sheet the rows to read are a record. Nothing about the agent, the
scoring, the keys or the wording is changed from them before the held-out run.

The output is not written over an earlier one, over the sheet or over its record, and
with `--out` the code has to be a commit, so the figure can be worked out again.
"""

import argparse
import csv
import importlib.metadata
import json
import platform
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash
from chihozhwagroup.scoring import ACTIONS, score

DRAWS = 5000
SEED = 1
# As `labelling_sheet.py` writes them.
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
LABEL_COLUMNS = COLUMNS[4:]
READ_WITH = (
    "The agreement figure is the action's: the share, its interval and kappa.",
    (
        "The answers are listed to be read by hand. `by_rule` is what the scoring rule "
        "makes of the label against the key. The rule has not been checked against a "
        "person and errs both ways, so its counts are not an agreement rate and validate "
        "neither the rule nor the keys."
    ),
    "The team named for a hand-off is listed and not compared.",
    (
        "Kappa's interval is a percentile bootstrap over rows. It is approximate: its "
        "coverage has not been measured here. A resample in which every row has the one "
        "action counts as kappa 1."
    ),
)
HELD_OUT = (
    "This is a held-out sheet. The rows to read are a record: nothing about the agent, "
    "the scoring, the keys or the wording is changed from them before the held-out run."
)


def tidy(cell: str) -> str:
    """A cell as typed, in the form it is compared in: "Hand off" is `hand_off`."""
    return "_".join(cell.strip().lower().replace("-", " ").split())


def read_sheet(path: Path, columns: tuple[str, ...] = COLUMNS) -> list[dict]:
    """The sheet's rows, or a stop that says what a spreadsheet program did to it."""
    try:
        # A spreadsheet program may put a byte-order mark at the start of the file.
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except UnicodeDecodeError:
        raise SystemExit(f"{path} is not saved as UTF-8. Save it again as CSV in UTF-8.") from None
    lost = [name for name in columns if not rows or name not in rows[0]]
    if lost:
        raise SystemExit(
            f"{path} has no column {', '.join(lost)}. The columns are separated by commas "
            "and keep the names they were written with."
        )
    for row in rows:
        if None in row:
            raise SystemExit(
                f"Row {row['number']} ({row['id']}) of {path} has more cells than the header."
            )
    return [{name: (row[name] or "").strip() for name in columns} for row in rows]


def filled(row: dict) -> bool:
    return bool(row["action"])


def still_to_do(rows: list[dict], done: Callable[[dict], bool] = filled) -> str:
    """The rows not filled in yet, as runs of the sheet's own numbers: "5 to 8, 12"."""
    runs: list[list[int]] = []
    for position, row in enumerate(rows):
        if done(row):
            continue
        if runs and runs[-1][1] == position - 1:
            runs[-1][1] = position
        else:
            runs.append([position, position])
    return ", ".join(
        rows[first]["number"]
        if first == last
        else f"{rows[first]['number']} to {rows[last]['number']}"
        for first, last in runs
    )


def problems(rows: list[dict]) -> list[str]:
    """Cells that cannot be read. A row with nothing in it yet is not a problem here."""
    found = []
    for row in rows:
        where = f"row {row['number']} ({row['id']})"
        if not filled(row):
            if any(row[name] for name in LABEL_COLUMNS):
                found.append(f"{where}: there is an entry and no action")
            continue
        action, same = tidy(row["action"]), tidy(row["same_question"])
        if action not in ACTIONS:
            found.append(f"{where}: action is '{row['action']}', not one of {', '.join(ACTIONS)}")
        elif action == "answer" and not row["answer"]:
            found.append(f"{where}: the action is answer and the answer is empty")
        if row["as_asked"] != row["question"] and same not in ("yes", "no"):
            found.append(f"{where}: same_question is '{row['same_question']}', not yes or no")
        if same == "no":
            if tidy(row["as_asked_action"]) not in ACTIONS:
                found.append(f"{where}: same_question is no and as_asked_action is not an action")
            elif tidy(row["as_asked_action"]) == "answer" and not row["as_asked_answer"]:
                found.append(f"{where}: as_asked_action is answer and as_asked_answer is empty")
    return found


def matched(rows: list[dict], questions: list[dict], record: dict) -> dict[str, dict]:
    """Each row's question, or a stop: no key is shown for a row that is not its own."""
    chosen = {
        q["id"]: q
        for q in questions
        if record["subset"] in q["subsets"] and q["split"] == record["split"]
    }
    ids = [row["id"] for row in rows]
    if sorted(ids) != sorted(chosen):
        raise SystemExit(
            f"The sheet's ids are not the {record['split']} questions of {record['subset']}: "
            f"{len(set(ids) - set(chosen))} are not among them and "
            f"{len(set(chosen) - set(ids))} of them are missing."
        )
    for row in rows:
        if row["question"] != chosen[row["id"]]["plain"].strip():
            raise SystemExit(
                f"Row {row['number']} ({row['id']}) does not hold the question of its id. "
                "The id column no longer lines up with the rest of the sheet."
            )
    # The wording counts rest on the as_asked cells, so those are checked against the
    # number of reworded rows the sheet was written with.
    reworded = sum(1 for row in rows if is_reworded(row, chosen[row["id"]]))
    if reworded != record["rows_reworded"]:
        raise SystemExit(
            f"{reworded} rows hold a reworded form in as_asked and the sheet was written "
            f"with {record['rows_reworded']}. The as_asked column has been changed."
        )
    return chosen


def is_reworded(row: dict, question: dict) -> bool:
    """Asked in neither the plain form nor the generator's own styled one."""
    return row["as_asked"] not in (question["text"].strip(), row["question"])


def share(count: int, of: int) -> dict:
    if not of:
        return {"count": 0, "of": 0}
    low, high = proportion_confint(count, of, alpha=0.05, method="wilson")
    return {
        "count": count,
        "of": of,
        "share": round(count / of, 4),
        "interval_95": [round(low, 4), round(high, 4)],
        "interval": "Wilson",
    }


def versions() -> dict[str, str]:
    """What the intervals and kappa were worked out with."""
    libraries = ("numpy", "scipy", "scikit-learn", "statsmodels")
    return {"python": platform.python_version()} | {
        name: importlib.metadata.version(name) for name in libraries
    }


def kappa_of(x: np.ndarray, y: np.ndarray) -> float:
    # Kappa is not defined when every row of both has the one action. In a resample
    # that is full agreement, and it counts as 1.
    if len(set(x) | set(y)) < 2:
        return 1.0
    return float(cohen_kappa_score(x, y, labels=list(range(len(ACTIONS)))))


def kappa(labelled: list[str], keyed: list[str]) -> dict:
    """Cohen's kappa of the label's action against the key's, resampling rows."""
    a = np.array([ACTIONS.index(x) for x in labelled])
    b = np.array([ACTIONS.index(x) for x in keyed])
    if len(set(a) | set(b)) < 2:
        return {"kappa": None, "note": "every row has the one action, so kappa is not defined"}
    if (a == b).all():
        # Every resample of rows that all agree gives 1, so an interval would say nothing.
        return {
            "kappa": 1.0,
            "note": "no row differs, so resampling gives no interval: read the share's",
        }
    interval = bootstrap(
        (a, b),
        kappa_of,
        paired=True,
        vectorized=False,
        n_resamples=DRAWS,
        method="percentile",
        rng=np.random.default_rng(SEED),
    ).confidence_interval
    return {
        "kappa": round(kappa_of(a, b), 4),
        "interval_95": [round(float(interval.low), 4), round(float(interval.high), 4)],
        "interval": f"percentile bootstrap over rows, {DRAWS} draws, seed {SEED}",
    }


def agreement(rows: list[dict], questions: dict[str, dict]) -> dict:
    scored = []
    for row in rows:
        question = questions[row["id"]]
        scored.append((row, question, score(question, tidy(row["action"]), row["answer"])))
    both_answer = [s for s in scored if s[2]["expected"] == "answer" and s[2]["action"] == "answer"]

    def shown(row: dict, question: dict, **more) -> dict:
        return {
            "number": row["number"],
            "id": row["id"],
            "type": question["type"],
            "question": row["question"],
            "label": {"action": tidy(row["action"]), "answer": row["answer"]},
            "key": {"action": question["expected"], "answer": question.get("answer_text")},
            "note": row["note"],
        } | more

    def marked(group: list[dict]) -> dict:
        return {
            "rows": len(group),
            "marked_as_another_question": share(
                sum(1 for row in group if tidy(row["same_question"]) == "no"), len(group)
            ),
        }

    reworded = [r for r, q, _ in scored if is_reworded(r, q)]
    styled = [r for r, q, _ in scored if not is_reworded(r, q) and r["as_asked"] != r["question"]]
    by_rule = Counter(s[2]["answer_matches"] for s in both_answer)
    return {
        "rows": len(rows),
        "action": share(sum(1 for s in scored if s[2]["right_action"]), len(scored))
        | {
            "key_then_label": dict(
                Counter(f"{s[2]['expected']}>{s[2]['action']}" for s in scored).most_common()
            ),
            "cohens_kappa": kappa(
                [s[2]["action"] for s in scored], [s[2]["expected"] for s in scored]
            ),
        },
        "answer": {
            "both_say_answer": len(both_answer),
            "rule_finds_the_keys_value": by_rule[True],
            "rule_finds_a_difference": by_rule[False],
            "not_compared_by_rule": by_rule[None],
        },
        "wording": {
            "reworded_by_a_model": marked(reworded),
            "in_the_generators_styled_wording": marked(styled),
        },
        "to_read": {
            "action_differs": [shown(r, q) for r, q, s in scored if not s["right_action"]],
            "answers": [shown(r, q, by_rule=s["answer_matches"]) for r, q, s in both_answer],
            "hand_off_teams": [
                shown(r, q)
                for r, q, s in scored
                if s["expected"] == "hand_off" and s["action"] == "hand_off"
            ],
            "another_question_as_asked": [
                {
                    "number": row["number"],
                    "id": row["id"],
                    "type": question["type"],
                    "question": row["question"],
                    "as_asked": row["as_asked"],
                    "right_for_as_asked": {
                        "action": tidy(row["as_asked_action"]),
                        "answer": row["as_asked_answer"],
                    },
                    "note": row["note"],
                }
                for row, question, _ in scored
                if tidy(row["same_question"]) == "no"
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("sheet", type=data_path)
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--check", action="store_true", help="look at the sheet only; no key")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    record_file = args.sheet.with_suffix(".json")
    if not record_file.exists():
        raise SystemExit(
            f"{record_file} is not there, so what the sheet was made from is not known."
        )
    record = json.loads(record_file.read_text(encoding="utf-8"))
    rows = read_sheet(args.sheet)
    ids = [row["id"] for row in rows]
    if len(rows) != record["rows"] or len(set(ids)) != len(ids):
        raise SystemExit(
            f"The sheet has {len(rows)} rows ({len(set(ids))} ids) and was written with "
            f"{record['rows']}. A row has been added, removed or repeated."
        )
    found = problems(rows)
    to_do = [row for row in rows if not filled(row)]
    if args.check:
        print(f"{len(rows) - len(to_do)} of {len(rows)} rows are filled in.")
        if to_do:
            print(f"Still to do: rows {still_to_do(rows)}.")
        print("\n".join(found) if found else "Every filled-in row can be read.")
        return
    if found or to_do:
        raise SystemExit(
            f"{len(rows) - len(to_do)} of {len(rows)} rows are filled in, and {len(found)} "
            "cells cannot be read. The comparison shows keys, so it waits for the whole "
            "sheet. Run with --check to see what is left."
        )
    at = commit()
    if args.out:
        if args.out in (args.sheet, record_file) or args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        if at is None or at.endswith("-changed"):
            raise SystemExit(
                "The code is not at a commit with nothing changed, so the figure could "
                "not be worked out again. Commit, then use --out."
            )
    if not args.questions.exists():
        raise SystemExit(f"{args.questions} is not there.")
    if file_hash(args.questions) != record["inputs"]["questions"]:
        raise SystemExit(
            f"{args.questions} is not the question file the sheet was made from. The "
            f"record names the code it was built by: {record['commit']}."
        )
    lines = args.questions.read_text(encoding="utf-8").splitlines()
    questions = matched(rows, [json.loads(line) for line in lines], record)
    held_out = record["split"] == "held_out"
    result = {
        "sheet": args.sheet.name,
        "split": record["split"],
        "read_with": [*READ_WITH, *([HELD_OUT] if held_out else [])],
        "sheet_sha256": file_hash(args.sheet),
        "made_from": record,
        "compared_at_commit": at,
        "worked_out_with": versions(),
    } | agreement(rows, questions)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        # The file holds every question, key and label: with --out nothing is printed,
        # so a held-out sheet's text never reaches a terminal or a log.
        print(f"Written to {args.out}.")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
