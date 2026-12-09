"""Compare two runs on the questions they share, question by question.

Both runs answered the same questions, so the comparison is paired: what matters is the
questions one run got right and the other got wrong. Only questions scored in both runs
are used. The test is the exact McNemar test on those discordant pairs (statsmodels).

The interval on the difference is a bootstrap (SciPy, percentile). Several questions
can ask about the same thing in different words, and their results move together, so
whole groups of questions that share a key are resampled, not single questions. The
keys come from the question set.

    uv run python scripts/compare_runs.py data/runs/baseline-smoke-reworded data/runs/strict-smoke-reworded

The same comparison is then given for the questions to answer, to decline and to hand
off, each apart (`by_what_was_expected`), because a change can gain on one kind and not
on another. These are a way to read the one difference, not tests of their own: there
are several of them, they were not planned, and nothing is decided on them.

The grouped test is made of random sign flips, so it cannot give a p-value below
`smallest_grouped_p`. A value at that floor is to be written as "below 0.0001", never as
a number and never as zero. The floor is the whole comparison's. Within a kind with 16
or fewer groups of questions every pattern of signs is tried, and the smallest p-value
is then higher: 2 in 2 to the power of the number of groups.

Two runs made from different question files are not compared as they stand, because an
answer key may differ between the files. `--one-key` scores both runs' saved replies by
the file given as `--questions` first, and the output says that it did.

`--hand-off-on-a-decline-counts` gives the whole comparison a second time, with a
hand-off on a question to decline counted right in both runs, as the summary of one run
counts it in `correct_if_a_hand_off_on_a_decline_counts`. It is worked out as the first
is, by the same tests with the same seed, and written under
`if_a_hand_off_on_a_decline_counts`. The score a change is decided on is the first one,
which counts such a hand-off wrong. The second shows how much of a difference rests on
hand-offs turned into declines, or declines into hand-offs.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap, permutation_test
from statsmodels.stats.contingency_tables import mcnemar

from chihozhwagroup.baseline import if_a_hand_off_on_a_decline_counts
from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash
from chihozhwagroup.scoring import score

# What `answer_keys.scored_with` says when nothing was scored again here.
OWN_SCORES = "each run's own scores"
# Random sign flips for the grouped test. The smallest p-value it can give is 2 in one
# more than this.
FLIPS = 100_000
SMALLEST_P = 2 / (FLIPS + 1)
# What is kept of the comparison within one kind of question.
WITHIN = ("questions", "groups_resampled", "correct_a", "correct_b", "right_in_a_only")
WITHIN += ("right_in_b_only", "difference_b_minus_a", "difference_95_interval")
WITHIN += ("grouped_sign_flip_p",)


def load(run: Path) -> dict[str, dict]:
    lines = (run / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return {json.loads(line)["id"]: json.loads(line) for line in lines}


def question_keys(questions: Path) -> dict[str, str]:
    lines = questions.read_text(encoding="utf-8").splitlines()
    return {row["id"]: row["key"] for row in map(json.loads, lines)}


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value that the two kinds of discordant pair are equally likely."""
    if only_a + only_b == 0:
        return 1.0
    return float(mcnemar([[0, only_a], [only_b, 0]], exact=True).pvalue)


def compare(
    a: dict[str, dict],
    b: dict[str, dict],
    keys: dict[str, str] | None = None,
    seed: int = 1,
    draws: int = 10_000,
) -> dict:
    shared = sorted(
        i for i in a if i in b and a[i]["correct"] is not None and b[i]["correct"] is not None
    )
    pairs = [(bool(a[i]["correct"]), bool(b[i]["correct"])) for i in shared]
    only_a = sum(1 for x, y in pairs if x and not y)
    only_b = sum(1 for x, y in pairs if y and not x)
    # One row per group of questions with the same key: the sum of (b - a), and the count.
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for i, (x, y) in zip(shared, pairs, strict=True):
        group = groups[(keys or {}).get(i, i)]
        group[0] += y - x
        group[1] += 1
    gained = np.array([group[0] for group in groups.values()], dtype=float)
    counted = np.array([group[1] for group in groups.values()], dtype=float)
    spread: list[float] | None
    if only_a + only_b and len(groups) == 1:
        # One group cannot be resampled, so there is no interval; and with its sign
        # flipped the sum is as far from nothing as it was, so the test says nothing.
        spread, grouped_p = None, 1.0
    elif only_a + only_b:
        interval = bootstrap(
            (gained, counted),
            lambda g, n: g.sum() / n.sum(),
            paired=True,
            vectorized=False,
            n_resamples=draws,
            method="percentile",
            rng=np.random.default_rng(seed),
        ).confidence_interval
        spread = [round(float(interval.low), 4), round(float(interval.high), 4)]
        # McNemar's test treats every question as independent. This one does not: under
        # no real difference, each group of questions with one key is as likely to have
        # gained as lost, so the sign of each group's sum is flipped at random.
        grouped_p = float(
            permutation_test(
                (gained,),
                lambda x, axis: x.sum(axis=axis),
                permutation_type="samples",
                vectorized=True,
                n_resamples=FLIPS,
                batch=2000,
                alternative="two-sided",
                rng=np.random.default_rng(seed),
            ).pvalue
        )
    else:
        # No question differs, in one group or in many: every resample gives no
        # difference, so the interval is known without one.
        spread, grouped_p = [0.0, 0.0], 1.0
    return {
        "questions": len(pairs),
        "groups_resampled": len(groups),
        "correct_a": round(sum(x for x, _ in pairs) / len(pairs), 4),
        "correct_b": round(sum(y for _, y in pairs) / len(pairs), 4),
        "right_in_a_only": only_a,
        "right_in_b_only": only_b,
        "discordant_share": round((only_a + only_b) / len(pairs), 4),
        "difference_b_minus_a": round((only_b - only_a) / len(pairs), 4),
        "difference_95_interval": spread,
        # Not rounded: a correction for several tests multiplies these.
        "mcnemar_exact_p": mcnemar_exact(only_a, only_b),
        "grouped_sign_flip_p": grouped_p,
        "actions_a": dict(Counter(f"{a[i]['expected']}>{a[i]['action']}" for i in shared)),
        "actions_b": dict(Counter(f"{b[i]['expected']}>{b[i]['action']}" for i in shared)),
    }


def by_what_was_expected(
    a: dict[str, dict], b: dict[str, dict], keys: dict[str, str] | None = None, **how: int
) -> dict[str, dict]:
    """The comparison within the questions to answer, to decline and to hand off.

    What was expected is the question's own, so it is the same in both runs. Each
    difference is a share of that kind's questions, not of all of them: the counts of
    questions right in one run only are what add up to the whole.
    """
    kinds = sorted({row["expected"] for i, row in a.items() if i in b})
    found = {}
    for kind in kinds:
        ids = [i for i in a if i in b and a[i]["expected"] == kind]
        scored = [i for i in ids if a[i]["correct"] is not None and b[i]["correct"] is not None]
        if not scored:
            found[kind] = {"questions": 0}
            continue
        within = compare({i: a[i] for i in ids}, {i: b[i] for i in ids}, keys, **how)
        found[kind] = {name: within[name] for name in WITHIN}
    return found


HAND_OFFS_COUNTED = (
    "The same comparison with a hand-off on a question to decline counted right in both "
    "runs. The score a change is decided on is the main comparison's, outside this "
    "block, which counts such a hand-off wrong, so that the questions a score covers do "
    "not depend on what the model did. Nothing is decided on this one. It is not an "
    "upper bound on either run's score: where a hand-off is the right thing to do, a "
    "decline is wrong, and no label says which questions those are. A p-value at "
    "`smallest_grouped_p` is written as below 0.0001, as in the main comparison."
)


def with_hand_offs_counted(
    a: dict[str, dict], b: dict[str, dict], keys: dict[str, str] | None = None, **how: int
) -> dict:
    """The comparison a second time, with a hand-off on a question to decline counted right.

    Only the mark of such a row changes, and by the rule the summary of one run uses.
    The rest is worked out as the first comparison is.
    """
    lenient_a, lenient_b = (
        {i: row | {"correct": if_a_hand_off_on_a_decline_counts(row)} for i, row in rows.items()}
        for rows in (a, b)
    )
    # How many marks that changes in each run, among the questions both runs hold.
    counted = {
        name: sum(
            1
            for i, row in rows.items()
            if i in a and i in b and row["expected"] == "decline" and row["action"] == "hand_off"
        )
        for name, rows in (("a", a), ("b", b))
    }
    return (
        {"read_with": HAND_OFFS_COUNTED, "hand_offs_on_a_question_to_decline": counted}
        | compare(lenient_a, lenient_b, keys, **how)
        | {
            "smallest_grouped_p": SMALLEST_P,
            "by_what_was_expected": by_what_was_expected(lenient_a, lenient_b, keys, **how),
        }
    )


def coverage(a: dict[str, dict], b: dict[str, dict], questions: Path) -> dict[str, int]:
    """How much of the development set both runs hold, and how much else."""
    development = {
        q["id"]
        for q in map(json.loads, questions.read_text(encoding="utf-8").splitlines())
        if q["split"] == "development"
    }
    both = set(a) & set(b)
    return {
        "development_questions": len(both & development),
        "of": len(development),
        "other_questions": len(both - development),
    }


def produced_by(run: Path) -> dict | None:
    record = run / "run.json"
    return json.loads(record.read_text(encoding="utf-8")) if record.exists() else None


def scored_at(made: dict | None) -> list:
    """The commits a run's scores are from: its last rescore, or else each commit it ran at."""
    made = made or {}
    return made.get("rescored_at", [])[-1:] or made.get("commits", [])


def answer_keys(records: dict[str, dict | None], questions: Path, one_key: bool) -> dict:
    """What each run was scored by, and whether the two can be compared.

    A rebuilt question file can hold another answer key for the same question, and the
    scoring rule changes from one commit to another. Two runs scored by different files
    or rules can then differ on a question where the model said the same thing, and that
    difference is the key's or the rule's, not the model's. So such runs are not
    compared as they stand: the comparison stops, or with `--one-key` both runs' saved
    replies are scored again here by the one file given and the rule at this commit.
    """
    made_from = {
        name: (made or {}).get("inputs", {}).get("questions") for name, made in records.items()
    }
    known = None not in made_from.values()
    differ: bool | str = made_from["a"] != made_from["b"] if known else "not known"
    if differ and not one_key:
        raise SystemExit(
            (
                "The two runs were made from different question files"
                if known
                else "A run has no record of the question file it was made from"
            )
            + ", so an answer key may have changed between them and a difference would "
            "not be the model's alone. Give --one-key to score both runs' saved replies "
            "by the file given as --questions, and say so wherever the result is used."
        )
    rules = {name: scored_at(made) for name, made in records.items()}
    one_rule = len(rules["a"]) == 1 and rules["a"] == rules["b"]
    if not one_key:
        if not one_rule or not rules["a"][0] or str(rules["a"][0]).endswith("-changed"):
            raise SystemExit(
                f"The two runs' scores are not from one commit (a: {rules['a']}, b: "
                f"{rules['b']}), so the scoring rule may differ between them and a "
                "difference would not be the model's alone. Score both again from one "
                "checkout with no changes in it (baseline --rescore), or give --one-key "
                "to score both runs' saved replies here."
            )
        return {
            "made_from": made_from,
            "question_files_differ": differ,
            "scored_with": OWN_SCORES,
            "scored_at_commit": rules["a"][0],
        }
    return {
        "made_from": made_from,
        "question_files_differ": differ,
        "scored_with": file_hash(questions),
        # The scores compared are from the rules at this commit, not the runs' own.
        "scored_at_commit": commit(),
    }


def scored_by(rows: dict[str, dict], questions: Path) -> dict[str, dict]:
    """The run's saved replies scored by this question file. Nothing is written.

    Every row has to be in the file: a row left out without a word would make the
    comparison one of fewer questions than the runs hold.
    """
    by_id = {q["id"]: q for q in map(json.loads, questions.read_text("utf-8").splitlines())}
    missing = [i for i in rows if i not in by_id]
    if missing:
        raise SystemExit(
            f"{len(missing)} of the run's {len(rows)} questions are not in {questions}, "
            "so it cannot be scored by that file."
        )
    return {
        i: row | score(by_id[i], row["action"], row.get("reply", "")) for i, row in rows.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("a", type=data_path)
    parser.add_argument("b", type=data_path)
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--out", type=data_path)
    parser.add_argument(
        "--one-key",
        action="store_true",
        help="score both runs' saved replies by --questions before comparing them",
    )
    parser.add_argument(
        "--hand-off-on-a-decline-counts",
        action="store_true",
        help="compare a second time with a hand-off on a question to decline counted right",
    )
    args = parser.parse_args()
    a, b = load(args.a), load(args.b)
    records = {"a": produced_by(args.a), "b": produced_by(args.b)}
    keys = answer_keys(records, args.questions, args.one_key)
    if args.one_key:
        a, b = scored_by(a, args.questions), scored_by(b, args.questions)
    result = {
        "runs": {"a": args.a.name, "b": args.b.name},
        "run_records": records,
        "answer_keys": keys,
        "covers": coverage(a, b, args.questions),
    } | compare(a, b, question_keys(args.questions))
    result |= {
        "smallest_grouped_p": SMALLEST_P,
        "by_what_was_expected": by_what_was_expected(a, b, question_keys(args.questions)),
    }
    if args.hand_off_on_a_decline_counts:
        result["if_a_hand_off_on_a_decline_counts"] = with_hand_offs_counted(
            a, b, question_keys(args.questions)
        )
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
