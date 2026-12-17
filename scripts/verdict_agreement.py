"""Compare a filled sheet of verdicts with what the scoring rule made of the same replies.

The sheet comes from `verdict_sheet.py`: a run's replies, each to be marked right or
wrong by hand against a blind label. This reads it back and sets the hand's verdict
beside the rule's.

    uv run python scripts/verdict_agreement.py data/labels/verdicts-development.csv --check

    uv run python scripts/verdict_agreement.py data/labels/verdicts-development.csv --run data/runs/baseline-development-f307f40 --out data/labels/verdicts-development-agreement.json

`--check` looks only at the sheet: which rows are still to do, and any cell it cannot
read. Without it every row has to be filled in, because the output shows the rule's
verdicts and the keys. For a held-out sheet a message about a row names it by its
number alone, and a cell that cannot be read is named by its column and not shown: what
was typed there may be a note or a key's value.

The sheet withholds the key, the question's type and the verdicts of the rule and the
judge. It cannot know what else was in view while it was marked: `label_agreement.py`
run without `--check` prints the keys of the same questions, so the verdicts are marked
before that is run.

Before anything is compared, each row's cells are checked against the hash in the
sheet's record, and its reply against the run's rows as they are now. A run that has
been scored again keeps its replies, so the sheet holds for the new scores, and the
output names the commit the rule's verdicts are from.

What is reported:

- The rule against the hand, over the rows both give a verdict on: how often they agree
  (Wilson interval), the table of one against the other, Cohen's kappa (bootstrap
  interval over rows), the share right by each, and an exact McNemar test of whether
  the rule errs one way more than the other. A rule that passes wrong replies as often
  as it fails right ones can agree poorly and still give an unbiased rate.
- The same over the rows whose label marked the form asked as the same question. Where
  a rewording changed the question, the rule scores against the key of the question as
  written and the hand against the question as asked, whatever the rule does. That is
  the same in both arms of a comparison of two runs, so the pass mark is taken over
  these rows, and the figure over all rows shows what the rewording adds.
- The pass mark, which was set before any verdict was marked: kappa of 0.80 or more
  with the lower end of its interval at 0.60 or more, and the share right by rule
  within 5 points of the share right by hand.
- With `--judge`, the same for the judge model's verdict on correctness: over the rows
  it rules on, over those marked as the same question, and its own pass mark there
  (the same three clauses as the rule's, the share right within 5 points included).
  The judge gives that verdict only on an answer to a question that has one, and it
  has to have reached every row of the sheet. The rule also gives a verdict where the
  action alone decides, so the two are not over the same rows: both are given once
  more against the hand over the same-question answers that both rule on.
- The disagreements by question type, and by what can be told about the cause without
  reading: the reworded form was marked as another question, the label's action is not
  the key's, or neither.
- Every disagreement, to be read by hand, with the key, the label, the reply and both
  verdicts. Rows marked unsure and rows the rule does not score are listed apart.

The rows are the blind-labelled questions of one split, with one verdict each. The
figures are for those rows of that run. This is the command the reported agreement of
the rule and of the judge with a person comes from.

The output is not written over an earlier one, and with `--out` this code, the sheet,
the run's scores and the judge's verdicts all have to be from a commit, so the figure
can be worked out again.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import label_agreement as labels
import numpy as np
import verdict_sheet as written
from scipy.stats import bootstrap
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.contingency_tables import mcnemar

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

DRAWS = 5000
SEED = 1
VERDICTS = ("right", "wrong", "unsure")
NAMES = {True: "right", False: "wrong"}
# Set before any verdict was marked, and for the judge before its figure was worked out.
PASS_MARK = {"kappa_at_least": 0.80, "interval_low_at_least": 0.60, "shares_within_points": 5.0}
READ_WITH = (
    (
        "The rows are the blind-labelled questions of one split, with one verdict each. "
        "The figures are for those rows of this run."
    ),
    (
        "The sheet shows the marker their own label and withholds the key, the "
        "question's type and the verdicts of the rule and the judge. It does not know "
        "what else was in view while it was marked."
    ),
    (
        "Kappa's interval is a percentile bootstrap over rows. It is approximate: its "
        "coverage has not been measured here. A resample in which every row has the one "
        "verdict from both counts as kappa 1."
    ),
    (
        "The causes are what can be told without reading: the first two say the rule and "
        "the hand were not marking against the same right answer. They do not say which "
        "of the two is right."
    ),
    "The counts by question type are small. They show where to read, not a rate.",
)
WITH_THE_JUDGE = (
    "The two pass marks are not over the same rows. The rule's is over every "
    "same-question row it scores, those the action alone decides included. The judge "
    "rules only on an answer to a question that has one, so its mark is over those "
    "answers. To set one beside the other, read on_the_same_question_answers_both_rule_on."
)
SAME_QUESTION = "the rows whose label marked the form asked as the same question"
HELD_OUT = (
    "This is a held-out sheet. The rows to read are a record: nothing about the agent, "
    "the scoring, the keys or the wording is changed from them before the held-out run."
)
ANOTHER_QUESTION = "the reworded form was marked as another question"
ANOTHER_ACTION = "the label's action is not the key's"
NEITHER = "neither: the reading of the reply, or the value of the answer"


def filled(row: dict) -> bool:
    return bool(row["verdict"])


def where(row: dict, held_out: bool = False) -> str:
    """How a message names a row: by its number, and by its id unless the sheet is held-out."""
    return f"row {row['number']}" + ("" if held_out else f" ({row['id']})")


def unread(row: dict, column: str, allowed: str, held_out: bool = False) -> str:
    """What is said of a cell that cannot be read. A held-out sheet's cell is not shown:
    what was typed in the wrong column may be a note or the value of a key."""
    shown = "is" if held_out else f"is '{row[column]}',"
    return f"{where(row, held_out)}: {column} {shown} not {allowed}"


def problems(rows: list[dict], held_out: bool = False) -> list[str]:
    found = []
    for row in rows:
        if not filled(row):
            if row["note"]:
                found.append(f"{where(row, held_out)}: there is a note and no verdict")
        elif labels.tidy(row["verdict"]) not in VERDICTS:
            found.append(unread(row, "verdict", f"one of {', '.join(VERDICTS)}", held_out))
    return found


def kappa_of(x: np.ndarray, y: np.ndarray) -> float:
    if len(set(x) | set(y)) < 2:
        return 1.0
    return float(cohen_kappa_score(x, y, labels=[0, 1]))


def kappa(pairs: list[tuple[bool, bool]]) -> dict:
    a = np.array([int(first) for first, _ in pairs])
    b = np.array([int(second) for _, second in pairs])
    if len(set(a) | set(b)) < 2:
        return {"kappa": None, "note": "every row has the one verdict, so kappa is not defined"}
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


def against(pairs: list[tuple[bool, bool]], marker: str) -> dict:
    """A marker's verdicts against the hand's on the same rows: (marker, hand)."""
    n = len(pairs)
    if not n:
        return {"rows": 0}
    table = Counter(f"{NAMES[first]}>{NAMES[second]}" for first, second in pairs)
    passes, fails = table["right>wrong"], table["wrong>right"]
    one_way = 1.0
    if passes + fails:
        one_way = float(mcnemar([[0, passes], [fails, 0]], exact=True).pvalue)
    return {
        "rows": n,
        "agreement": labels.share(n - passes - fails, n),
        f"{marker}_then_hand": {
            name: table[name]
            for name in ("right>right", "right>wrong", "wrong>right", "wrong>wrong")
        },
        f"right_by_the_{marker}": labels.share(sum(1 for first, _ in pairs if first), n),
        "right_by_hand": labels.share(sum(1 for _, second in pairs if second), n),
        f"the_{marker}_passes_a_reply_marked_wrong": passes,
        f"the_{marker}_fails_a_reply_marked_right": fails,
        "one_way_more_than_the_other": {"exact_mcnemar_p": one_way},
        "cohens_kappa": kappa(pairs),
    }


def pass_mark(result: dict, marker: str = "rule") -> dict:
    """Whether a marker's agreement with the hand meets the mark set beforehand."""
    among = "" if marker == "rule" else f"the answers the {marker} rules on among "
    over = {"over": among + SAME_QUESTION}
    measured = result.get("cohens_kappa", {})
    if measured.get("kappa") is None:
        return PASS_MARK | over | {"met": None, "note": "kappa is not defined on these rows"}
    # Decided on the counts: a difference of shares that is 5 points exactly is not
    # always 5.0, and one of 5.04 is shown as 5.0.
    counts = (result[f"right_by_the_{marker}"]["count"], result["right_by_hand"]["count"])
    apart = 100 * abs(counts[0] - counts[1]) / result["rows"]
    within = 100 * abs(counts[0] - counts[1]) <= PASS_MARK["shares_within_points"] * result["rows"]
    return (
        PASS_MARK
        | over
        | {
            "kappa": measured["kappa"],
            "interval_low": measured["interval_95"][0],
            "points_apart": round(apart, 1),
            "met": measured["kappa"] >= PASS_MARK["kappa_at_least"]
            and measured["interval_95"][0] >= PASS_MARK["interval_low_at_least"]
            and within,
        }
    )


def agreement(
    rows: list[dict],
    results: dict[str, dict],
    questions: dict[str, dict],
    labels_used: dict[str, dict],
    judged: dict[str, bool] | None,
) -> dict:
    hand = {
        row["id"]: labels.tidy(row["verdict"]) == "right"
        for row in rows
        if labels.tidy(row["verdict"]) != "unsure"
    }
    rule = {i: bool(results[i]["correct"]) for i in hand if results[i]["correct"] is not None}

    def cause(i: str) -> str:
        if not labels_used[i]["same_question"]:
            return ANOTHER_QUESTION
        if labels_used[i]["action"] != questions[i]["expected"]:
            return ANOTHER_ACTION
        return NEITHER

    def shown(row: dict, **more) -> dict:
        question, result = questions[row["id"]], results[row["id"]]
        return {
            "number": row["number"],
            "id": row["id"],
            "type": question["type"],
            "as_asked": row["as_asked"],
            "key": {"action": question["expected"], "answer": question.get("answer_text")},
            "label": {"action": row["right_action"], "answer": row["right_answer"]},
            "reply": {"action": row["reply_action"], "text": row["reply"]},
            "by_rule": {"correct": result["correct"], "answer_matches": result["answer_matches"]},
            "by_judge": (judged or {}).get(row["id"]),
            "verdict": labels.tidy(row["verdict"]),
            "note": row["note"],
        } | more

    differing = [row for row in rows if row["id"] in rule and rule[row["id"]] != hand[row["id"]]]
    by_type: dict[str, Counter] = {}
    for i, by_rule in rule.items():
        counts = by_type.setdefault(questions[i]["type"], Counter())
        counts["rows"] += 1
        counts["the_rule_passes_a_reply_marked_wrong"] += by_rule and not hand[i]
        counts["the_rule_fails_a_reply_marked_right"] += hand[i] and not by_rule
    same = against([(rule[i], hand[i]) for i in rule if labels_used[i]["same_question"]], "rule")
    to_read: dict[str, list[dict]] = {
        "rule_and_hand_differ": [shown(row, cause=cause(row["id"])) for row in differing],
        "unsure": [shown(row) for row in rows if labels.tidy(row["verdict"]) == "unsure"],
        "not_scored_by_rule": [shown(row) for row in rows if results[row["id"]]["correct"] is None],
    }
    result = {
        "rows": len(rows),
        "verdicts": dict(Counter(labels.tidy(row["verdict"]) for row in rows).most_common()),
        "not_scored_by_rule": sum(1 for row in rows if results[row["id"]]["correct"] is None),
        "pass_mark": pass_mark(same),
        "rule_against_hand_on_the_same_question": same,
        "rule_against_hand": against([(rule[i], hand[i]) for i in rule], "rule")
        | {
            "disagreements_by_cause": {
                name: sum(1 for row in differing if cause(row["id"]) == name)
                for name in (ANOTHER_QUESTION, ANOTHER_ACTION, NEITHER)
            },
            "by_type": {name: dict(by_type[name]) for name in sorted(by_type)},
        },
        "to_read": to_read,
    }
    if judged is not None:
        ruled = [i for i in hand if i in judged]
        ruled_same = [i for i in ruled if labels_used[i]["same_question"]]
        judge_same = against([(judged[i], hand[i]) for i in ruled_same], "judge")
        both = [i for i in ruled_same if i in rule]
        result["judge_pass_mark"] = pass_mark(judge_same, "judge")
        result["judge_against_hand_on_the_same_question"] = judge_same
        result["judge_against_hand"] = against([(judged[i], hand[i]) for i in ruled], "judge")
        # The rule's rows include those the action alone decides, and the judge's do
        # not: here each is set against the hand on the same rows.
        result["on_the_same_question_answers_both_rule_on"] = {
            "rule_against_hand": against([(rule[i], hand[i]) for i in both], "rule"),
            "judge_against_hand": against([(judged[i], hand[i]) for i in both], "judge"),
        }
        to_read["judge_and_hand_differ"] = [
            shown(row, cause=cause(row["id"]))
            for row in rows
            if row["id"] in hand and row["id"] in judged and judged[row["id"]] != hand[row["id"]]
        ]
    return result


def not_a_commit(marks: dict[str, list]) -> str | None:
    """The first of these that is not from a commit with nothing changed, if any."""
    for what, found in marks.items():
        if not found or any(m is None or str(m).endswith("-changed") for m in found):
            return what
    return None


def judge_of(run: Path, ids: list[str], results: dict[str, dict]) -> tuple[dict, dict]:
    """The judge's verdicts on correctness for the sheet's rows, and what made them."""
    record_file, verdict_file = run / "judge.json", run / "judged.jsonl"
    for file in (record_file, verdict_file):
        if not file.exists():
            raise SystemExit(f"{file} is not there: the judge has not been run on {run.name}.")
    lines = verdict_file.read_text(encoding="utf-8").splitlines()
    by_id = {row["id"]: row for row in map(json.loads, filter(None, lines))}
    reached = [i for i in ids if i in by_id]
    if len(reached) != len(ids):
        raise SystemExit(
            f"The judge has reached {len(reached)} of the sheet's {len(ids)} rows. Run "
            "this again when it has finished, or without --judge."
        )
    # The judge rules on correctness only for an answer to a question that has one.
    due = [i for i in ids if (results[i]["expected"], results[i]["action"]) == ("answer",) * 2]
    made = json.loads(record_file.read_text(encoding="utf-8")) | {
        "rows_the_judge_rules_on": len(due),
        "no_verdict": sum(1 for i in due if by_id[i]["correct"] is None),
    }
    return {i: bool(by_id[i]["correct"]) for i in due if by_id[i]["correct"] is not None}, made


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("sheet", type=data_path)
    parser.add_argument("--run", type=data_path, help="the run folder the sheet was made from")
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--check", action="store_true", help="look at the sheet only")
    parser.add_argument("--judge", action="store_true", help="compare the judge's verdicts too")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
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
    held_out = record["labels_made_from"]["split"] == "held_out"
    found = problems(rows, held_out)
    to_do = [row for row in rows if not filled(row)]
    if args.check:
        print(f"{len(rows) - len(to_do)} of {len(rows)} rows are filled in.")
        if to_do:
            print(f"Still to do: rows {labels.still_to_do(rows, filled)}.")
        print("\n".join(found) if found else "Every filled-in row can be read.")
        return
    if found or to_do:
        raise SystemExit(
            f"{len(rows) - len(to_do)} of {len(rows)} rows are filled in, and {len(found)} "
            "cells cannot be read. The comparison shows the rule's verdicts, so it waits "
            "for the whole sheet. Run with --check to see what is left."
        )
    if args.run is None or args.run.name != record["run"]:
        raise SystemExit(f"Give --run the folder the sheet was made from: {record['run']}.")
    run_record_file = args.run / "run.json"
    if not run_record_file.exists():
        raise SystemExit(f"{run_record_file} is not there: {args.run} is not a run folder.")
    results = written.replies(args.run)
    for row in rows:
        named = "R" + where(row, held_out)[1:]
        if written.cells_hash(row) != record["cells_sha256"].get(row["id"]):
            raise SystemExit(
                f"{named}: the cells are not the ones the sheet was written with. A "
                "column no longer lines up with the rest, or a cell other than the "
                "verdict and the note was changed."
            )
        result = results.get(row["id"], {})
        if result.get("action") != row["reply_action"] or written.one_line(
            written.reply_of(result)
        ) != written.one_line(row["reply"]):
            raise SystemExit(f"{named}: the run no longer holds the reply that was marked.")
    run_record = json.loads(run_record_file.read_text(encoding="utf-8"))
    # A run scored again is scored whole, so its last mark is where every verdict of
    # the rule comes from. One never scored again was scored as it ran, at each commit.
    scored_at = run_record.get("rescored_at", [])[-1:] or run_record.get("commits", [])
    judged, judge_record = judge_of(args.run, ids, results) if args.judge else (None, None)
    at = commit()
    if args.out:
        if args.out in (args.sheet, record_file) or args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        marks = {"This code": [at], "The sheet": [record["commit"]], "The run's scoring": scored_at}
        if judge_record is not None:
            marks["The judge's run"] = judge_record.get("commits", [])
        what = not_a_commit(marks)
        if what:
            raise SystemExit(
                f"{what} is not from a commit with nothing changed, so the figure could "
                "not be worked out again."
            )
    if not args.questions.exists():
        raise SystemExit(f"{args.questions} is not there.")
    if file_hash(args.questions) != record["run_made_from"]["inputs"]["questions"]:
        raise SystemExit(f"{args.questions} is not the question file the run was made from.")
    lines = args.questions.read_text(encoding="utf-8").splitlines()
    questions = {q["id"]: q for q in map(json.loads, lines) if q["id"] in set(ids)}
    result = {
        "sheet": args.sheet.name,
        "split": record["labels_made_from"]["split"],
        "run": record["run"],
        "read_with": [
            *READ_WITH,
            *([WITH_THE_JUDGE] if args.judge else []),
            *([HELD_OUT] if held_out else []),
        ],
        "sheet_sha256": file_hash(args.sheet),
        "made_from": {k: v for k, v in record.items() if k not in ("cells_sha256", "labels_used")},
        "rule_scored_at_commits": scored_at,
        "judge_made_from": judge_record,
        "compared_at_commit": at,
        "worked_out_with": labels.versions(),
    } | agreement(rows, results, questions, record["labels_used"], judged)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
