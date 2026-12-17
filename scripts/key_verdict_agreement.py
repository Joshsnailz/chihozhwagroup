"""Compare a filled sheet of verdicts marked beside the key with the scoring rule's.

The sheet comes from `key_verdict_sheet.py`: replies of several runs, drawn by the kind
of answer key, each marked right or wrong by hand with the key in view. This reads it
back and sets the hand's verdict beside the rule's on the same reply.

    uv run python scripts/key_verdict_agreement.py data/labels/key-verdicts-development.csv --check

    uv run python scripts/key_verdict_agreement.py data/labels/key-verdicts-development.csv --runs data/runs --out data/labels/key-verdicts-development-agreement.json

    uv run python scripts/key_verdict_agreement.py data/labels/key-verdicts-development.csv --runs data/runs --baseline data/runs/baseline-development-f307f40

`--check` looks only at the sheet: which rows are still to do, and any cell it cannot
read. Without it every row has to be filled in, because the output shows the rule's
verdicts. `--runs` is the folder the sheet's runs are in.

`--baseline` is the folder of the run the sheet's runs are changes to. With it the
output counts the replies that are word for word that run's reply to the same question:
a change run often gives the baseline's reply again, and where the rule was written
with the baseline's replies in view such a reply is not a new one for it. The baseline
has to be made from the same questions, wording and knowledge base as the sheet's runs,
to hold a row for every question of the sheet, and may not be one of them: a run that
is not finished would have its missing rows counted as replies it did not give.
Without `--baseline` the count is left out, and the output says so.

Before anything is compared, each row's cells are checked against the hash in the
sheet's record, and its reply against the run's rows as they are now. The runs have to
be made from what they were when the sheet was written, and to have been scored last at
one commit, which the output names. The kinds are as the rule read them at the sheet's
commit; where that is not the commit of the scores, the output says so.

What is reported:

- The rule against the hand over the rows both give a verdict on: how often they agree
  (Wilson interval), the table of one against the other, Cohen's kappa, and an exact
  McNemar test of whether the rule errs one way more than the other. Kappa is given
  with two intervals: one from resampling rows, and one from resampling answer keys,
  because several rows may rest on one key and are not independent. The second is the
  one to go by. The Wilson interval counts rows apart.
- The same over the rows not marked as asking something else than the key answers.
- The pass mark, which was set before the sheet was marked. It has two clauses: kappa
  of 0.80 or more, and the lower end of its interval at 0.60 or more. It is taken over
  the rows where the key fits the question as asked, and the interval is the one from
  resampling answer keys. How far the share right by rule is from the share right by
  hand is given beside the mark, in points. That is a figure to read and not a clause:
  the mark for this sample was set without one, so whether it is met does not depend
  on it. (The mark `verdict_agreement.py` holds, for another sample, has such a clause.)
- By kind of key and by run: the rows, the answer keys they rest on, and how many the
  rule passed that the hand marked wrong and failed that the hand marked right.
- Every disagreement, to be read by hand, with the key, the reply and both verdicts.
  Rows marked unsure are listed apart.

The sample is drawn by kind of key, the same number of each where there are enough, so
its shares right are those of the sample and not of any run. The marker saw the key:
the figures say how the rule reads a reply against a key, not whether the key is right.

The output is not written over an earlier one, and with `--out` this code, the sheet
and the runs' scores all have to be from a commit, so the figure can be worked out
again.
"""

import argparse
import json
from collections import Counter

import key_verdict_sheet as written
import label_agreement as labels
import numpy as np
import verdict_agreement as marks
import verdict_sheet

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

READ_WITH = (
    (
        "The rows are drawn by kind of answer key, the same number of each where there "
        "are enough, from development questions that are not blind-labelled. The shares "
        "right are those of this sample, not of a run."
    ),
    (
        "The marker saw the answer key beside each reply, and not the rule's verdict, the "
        "run or the kind. The figures say how the rule reads a reply against a key, not "
        "whether the key is right. One verdict a row."
    ),
    (
        "Several rows may rest on one answer key, and the count of keys is given beside "
        "the rows. The Wilson intervals and kappa's first interval count such rows apart; "
        "kappa's second interval resamples answer keys. Both are percentile bootstraps "
        "and approximate: their coverage has not been measured here. A resample in which "
        "every row has the one verdict from both counts as kappa 1."
    ),
    "The counts by kind and by run are small. They show where to read, not a rate.",
    (
        "The pass mark was set before the sheet was marked, and has two clauses: kappa "
        "of 0.80 or more, and the lower end of its interval at 0.60 or more. It is taken "
        "over the rows not marked as asking something else than the key answers, with "
        "the interval of kappa that resamples answer keys. `beside_the_mark` gives how "
        "far the share right by rule is from the share right by hand, in points: a "
        "figure to read, which is no clause of the mark and does not decide `met`. It "
        "is a mark for this sample, read with the marker having seen the key."
    ),
)
# The mark for this sample, set before the sheet was marked: these two clauses and no
# other. The mark of `verdict_agreement.py` has a third, on the shares right, which was
# not set for this sample.
PASS_MARK = {name: marks.PASS_MARK[name] for name in ("kappa_at_least", "interval_low_at_least")}
KEY_FITS = "the rows not marked as asking something else than the key answers"
BY_ANSWER_KEY = "the one from resampling answer keys"
NOT_A_CLAUSE = (
    "How far the share right by rule is from the share right by hand, in points, worked "
    "out from the counts. It is given to be read beside the mark and is not a clause of "
    "it: `met` is decided on kappa and the lower end of its interval alone."
)
WORD_FOR_WORD = "word_for_word_the_baselines_reply"
NO_BASELINE = (
    "Not counted: give --baseline the folder of the run the sheet's runs are changes to, "
    "to count the replies that are word for word its reply to the same question."
)
SEEN_BEFORE = (
    f"`{WORD_FOR_WORD}` counts the replies that are the baseline's reply to the same "
    "question, letter for letter, where the baseline answered too. Such a reply is not "
    "a new one for the rule to read: where the rule was written or changed with the "
    "baseline's replies in view, it may have been shaped on that very text. The count "
    "says how many of the rows are of that kind. The agreement is not given apart for "
    "them here."
)


def problems(rows: list[dict]) -> list[str]:
    found = marks.problems(rows)
    for row in rows:
        if labels.tidy(row["asks_something_else"]) not in ("", "yes", "no"):
            found.append(marks.unread(row, "asks_something_else", "yes, no or empty"))
    return found


def scored_at(records: dict[str, dict]) -> str:
    """The one commit every run's scores are from, or a stop."""
    last = {
        name: (record.get("rescored_at", [])[-1:] or record.get("commits", []))
        for name, record in records.items()
    }
    found = {mark for commits in last.values() for mark in commits}
    if len(found) != 1 or any(len(commits) != 1 for commits in last.values()):
        raise SystemExit(
            f"The runs' scores are from {json.dumps(last)}. Score each run again from one "
            "checkout (baseline --rescore), so that one rule gives every verdict."
        )
    return found.pop()


def kappa_by_key(marked: list[tuple[bool, bool, str]]) -> dict:
    """Cohen's kappa of (rule, hand) with an interval from resampling answer keys, not rows."""
    groups: dict[str, list[tuple[int, int]]] = {}
    for rule, hand, key in marked:
        groups.setdefault(key, []).append((int(rule), int(hand)))
    keys = sorted(groups)
    whole = np.array([pair for key in keys for pair in groups[key]])
    if len(set(whole.ravel().tolist())) < 2:
        return {"kappa": None, "note": "every row has the one verdict, so kappa is not defined"}
    rng = np.random.default_rng(marks.SEED)
    drawn = []
    for _ in range(marks.DRAWS):
        chosen = rng.integers(len(keys), size=len(keys))
        sample = np.array([pair for at in chosen for pair in groups[keys[at]]])
        drawn.append(marks.kappa_of(sample[:, 0], sample[:, 1]))
    low, high = np.percentile(drawn, [2.5, 97.5])
    return {
        "kappa": round(marks.kappa_of(whole[:, 0], whole[:, 1]), 4),
        "interval_95": [round(float(low), 4), round(float(high), 4)],
        "interval": (
            f"percentile bootstrap over answer keys, {marks.DRAWS} draws, seed {marks.SEED}"
        ),
    }


def against(marked: list[tuple[bool, bool, str]]) -> dict:
    """The rule against the hand on rows given as (rule, hand, answer key)."""
    result = marks.against([(rule, hand) for rule, hand, _ in marked], "rule")
    if not marked:
        return result
    return result | {
        "answer_keys": len({key for _, _, key in marked}),
        "cohens_kappa_resampled_by_answer_key": kappa_by_key(marked),
    }


def pass_mark(result: dict) -> dict:
    """Whether the rule's agreement with the hand, where the key fits, meets the mark.

    The mark is kappa and the lower end of its interval, and nothing else. The interval
    read is the one from resampling answer keys, since several rows may rest on one key.
    The points between the two shares right are given beside it and decide nothing.
    """
    mark = PASS_MARK | {"over": KEY_FITS, "interval": BY_ANSWER_KEY}
    measured = result.get("cohens_kappa_resampled_by_answer_key", {})
    if measured.get("kappa") is None:
        return mark | {"met": None, "note": "kappa is not defined on these rows"}
    by_rule, by_hand = result["right_by_the_rule"]["count"], result["right_by_hand"]["count"]
    return mark | {
        "kappa": measured["kappa"],
        "interval_low": measured["interval_95"][0],
        "met": measured["kappa"] >= PASS_MARK["kappa_at_least"]
        and measured["interval_95"][0] >= PASS_MARK["interval_low_at_least"],
        "beside_the_mark": {
            "points_apart": round(100 * abs(by_rule - by_hand) / result["rows"], 1),
            "note": NOT_A_CLAUSE,
        },
    }


def word_for_word(
    ids: list[str], fits: set[str], drawn: dict[str, dict], results: dict, baseline: dict
) -> dict:
    """How many of the marked replies are the baseline's reply to the same question.

    `ids` are the rows given a verdict of right or wrong, and `fits` those among them
    where the key fits the question as asked.
    """

    def same(i: str) -> bool:
        # The baseline holds a row for every question of the sheet: that is checked
        # before anything is counted, so no reply is missed for want of a row.
        before = baseline[i]
        reply = results[drawn[i]["run"]][i]["reply"]
        return before.get("action") == "answer" and before.get("reply") == reply

    def counted(among: list[str]) -> dict:
        return {"count": sum(1 for i in among if same(i)), "of": len(among)}

    where_it_fits = [i for i in ids if i in fits]
    runs = sorted({drawn[i]["run"] for i in ids})
    return {
        "where_the_key_fits": counted(where_it_fits),
        "all_rows_given_a_verdict": counted(ids),
        "where_the_key_fits_by_run": {
            run: counted([i for i in where_it_fits if drawn[i]["run"] == run]) for run in runs
        },
    }


def counts(marked: list[tuple[bool, bool, str]]) -> dict:
    pairs = [(rule, hand) for rule, hand, _ in marked]
    return {
        "rows": len(pairs),
        "answer_keys": len({key for _, _, key in marked}),
        "right_by_the_rule": sum(1 for rule, _ in pairs if rule),
        "right_by_hand": sum(1 for _, hand in pairs if hand),
        "the_rule_passes_a_reply_marked_wrong": sum(1 for rule, hand in pairs if rule and not hand),
        "the_rule_fails_a_reply_marked_right": sum(1 for rule, hand in pairs if hand and not rule),
    }


def agreement(
    rows: list[dict],
    drawn: dict[str, dict],
    results: dict[str, dict],
    baseline: dict[str, dict] | None = None,
) -> dict:
    """`drawn` is the record's run and kind of each row; `results` each run's rows by id.

    `baseline` is the baseline run's rows by id, where its replies are to be compared.
    """

    def by_rule(i: str) -> bool:
        return bool(results[drawn[i]["run"]][i]["correct"])

    called = [row for row in rows if labels.tidy(row["verdict"]) != "unsure"]
    hand = {row["id"]: labels.tidy(row["verdict"]) == "right" for row in called}
    fits = {row["id"] for row in called if labels.tidy(row["asks_something_else"]) != "yes"}

    def shown(row: dict) -> dict:
        i = row["id"]
        return {
            "number": row["number"],
            "id": i,
            "run": drawn[i]["run"],
            "kind": drawn[i]["kind"],
            "as_asked": row["as_asked"],
            "key": row["key"],
            "reply": row["reply"],
            "by_rule": by_rule(i),
            "verdict": labels.tidy(row["verdict"]),
            "asks_something_else": labels.tidy(row["asks_something_else"]) == "yes",
            "note": row["note"],
        }

    def marked(ids) -> list[tuple[bool, bool, str]]:
        return [(by_rule(i), hand[i], drawn[i]["answer_key"]) for i in ids]

    def split_by(name: str, order: list[str]) -> dict:
        return {
            value: counts(marked(i for i in hand if drawn[i][name] == value)) for value in order
        }

    runs = sorted({entry["run"] for entry in drawn.values()})
    where_it_fits = against(marked(i for i in hand if i in fits))
    return {
        "rows": len(rows),
        "verdicts": dict(Counter(labels.tidy(row["verdict"]) for row in rows).most_common()),
        "marked_as_asking_something_else": sum(
            1 for row in rows if labels.tidy(row["asks_something_else"]) == "yes"
        ),
        "pass_mark": pass_mark(where_it_fits),
        "rule_against_hand": against(marked(hand)),
        "rule_against_hand_where_the_key_fits": where_it_fits,
        WORD_FOR_WORD: (
            {"not_counted": NO_BASELINE}
            if baseline is None
            else word_for_word(list(hand), fits, drawn, results, baseline)
        ),
        "by_kind": split_by("kind", list(written.KINDS)),
        "by_run": split_by("run", runs),
        "to_read": {
            "rule_and_hand_differ": [
                shown(row) for row in called if by_rule(row["id"]) != hand[row["id"]]
            ],
            "unsure": [shown(row) for row in rows if labels.tidy(row["verdict"]) == "unsure"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("sheet", type=data_path)
    parser.add_argument("--runs", type=data_path, help="the folder the sheet's runs are in")
    parser.add_argument(
        "--baseline", type=data_path, help="the run folder the sheet's runs are changes to"
    )
    parser.add_argument("--check", action="store_true", help="look at the sheet only")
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
    found = problems(rows)
    to_do = [row for row in rows if not marks.filled(row)]
    if args.check:
        print(f"{len(rows) - len(to_do)} of {len(rows)} rows are filled in.")
        if to_do:
            print(f"Still to do: rows {labels.still_to_do(rows, marks.filled)}.")
        print("\n".join(found) if found else "Every filled-in row can be read.")
        return
    if found or to_do:
        raise SystemExit(
            f"{len(rows) - len(to_do)} of {len(rows)} rows are filled in, and {len(found)} "
            "cells cannot be read. The comparison shows the rule's verdicts, so it waits "
            "for the whole sheet. Run with --check to see what is left."
        )
    if args.runs is None:
        raise SystemExit("Give --runs the folder the sheet's runs are in.")
    drawn = record["row"]
    results, records = {}, {}
    for name in record["runs"]:
        run_record_file = args.runs / name / "run.json"
        if not run_record_file.exists():
            raise SystemExit(f"{run_record_file} is not there: {name} is not in {args.runs}.")
        records[name] = json.loads(run_record_file.read_text(encoding="utf-8"))
        if written.made_from(records[name]) != written.made_from(record["runs"][name]):
            raise SystemExit(
                f"{name} is no longer made from the questions, wording and knowledge base "
                "it was made from when the sheet was written."
            )
        results[name] = verdict_sheet.replies(args.runs / name)
    unknown = sorted({entry["kind"] for entry in drawn.values()} - set(written.KINDS))
    if unknown:
        raise SystemExit(
            f"The sheet's record has a kind this code does not: {', '.join(unknown)}. "
            "Compare it from the commit the sheet was written at."
        )
    for row in rows:
        where = f"Row {row['number']} ({row['id']})"
        if row["id"] not in drawn or written.cells_hash(row) != drawn[row["id"]]["cells_sha256"]:
            raise SystemExit(
                f"{where}: the cells are not the ones the sheet was written with. A column "
                "no longer lines up with the rest, or a cell other than the verdict, "
                "asks_something_else and the note was changed."
            )
        result = results[drawn[row["id"]]["run"]].get(row["id"], {})
        if result.get("action") != "answer" or verdict_sheet.one_line(
            result.get("reply") or ""
        ) != verdict_sheet.one_line(row["reply"]):
            raise SystemExit(f"{where}: the run no longer holds the reply that was marked.")
        if result.get("correct") is None:
            raise SystemExit(f"{where}: the run has no verdict of the rule on this reply.")
    rule_at = scored_at(records)
    baseline, compared_with = None, None
    if args.baseline:
        if args.baseline.name in record["runs"]:
            raise SystemExit(
                f"{args.baseline.name} is one of the sheet's runs: its replies would each "
                "be compared with themselves. Give --baseline the run they are changes to."
            )
        baseline_record_file = args.baseline / "run.json"
        if not baseline_record_file.exists():
            raise SystemExit(f"{baseline_record_file} is not there: it is not a run folder.")
        made = written.made_from(json.loads(baseline_record_file.read_text(encoding="utf-8")))
        if any(made != written.made_from(record["runs"][name]) for name in record["runs"]):
            raise SystemExit(
                f"{args.baseline.name} is not made from the questions, wording and knowledge "
                "base the sheet's runs were made from, so its reply to a question is not a "
                "reply to the same thing asked."
            )
        baseline = verdict_sheet.replies(args.baseline)
        without = [row for row in rows if row["id"] not in baseline]
        if without:
            raise SystemExit(
                f"{args.baseline.name} has no row for {len(without)} of the sheet's "
                f"{len(rows)} questions (rows "
                f"{labels.still_to_do(rows, lambda row: row['id'] in baseline)}). A reply "
                "it has not given would be counted as one that differs: give --baseline a "
                "run that is finished and asked every question of the sheet."
            )
        compared_with = {
            "run": args.baseline.name,
            "results_sha256": file_hash(args.baseline / "results.jsonl"),
        }
    at = commit()
    if args.out:
        if args.out in (args.sheet, record_file) or args.out.exists():
            raise SystemExit(f"{args.out} is already there, and is not written over.")
        what = marks.not_a_commit(
            {"This code": [at], "The sheet": [record["commit"]], "The runs' scoring": [rule_at]}
        )
        if what:
            raise SystemExit(
                f"{what} is not from a commit with nothing changed, so the figure could "
                "not be worked out again."
            )
    another_rule = (
        "The kinds are as the rule read the replies at the sheet's commit, and the "
        "verdicts are from another: a row may be under a kind the rule no longer gives it."
    )
    result = {
        "sheet": args.sheet.name,
        "runs": sorted(record["runs"]),
        "read_with": [
            *READ_WITH,
            *([another_rule] if record["commit"] != rule_at else []),
            *([SEEN_BEFORE] if baseline is not None else []),
        ],
        "kinds_read_at_commit": record["commit"],
        "sheet_sha256": file_hash(args.sheet),
        "made_from": {k: v for k, v in record.items() if k not in ("row", "runs")},
        "rule_scored_at_commit": rule_at,
        "baseline": compared_with,
        "compared_at_commit": at,
        "worked_out_with": labels.versions(),
    } | agreement(rows, drawn, results, baseline)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
