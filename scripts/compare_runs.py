"""Compare two runs on the questions they share, question by question.

Both runs answered the same questions, so the comparison is paired: what matters is the
questions one run got right and the other got wrong. Only questions scored in both runs
are used. The test is the exact McNemar test on those discordant pairs (statsmodels).

The interval on the difference is a bootstrap (SciPy, percentile). Several questions
can ask about the same thing in different words, and their results move together, so
whole groups of questions that share a key are resampled, not single questions. The
keys come from the question set.

    uv run python scripts/compare_runs.py data/runs/baseline-smoke-reworded data/runs/strict-smoke-reworded
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import bootstrap
from statsmodels.stats.contingency_tables import mcnemar

from chihozhwagroup.config import data_path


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
    if only_a + only_b:
        interval = bootstrap(
            (gained, counted),
            lambda g, n: g.sum() / n.sum(),
            paired=True,
            vectorized=False,
            n_resamples=draws,
            method="percentile",
            rng=np.random.default_rng(seed),
        ).confidence_interval
        low, high = float(interval.low), float(interval.high)
    else:
        low = high = 0.0
    return {
        "questions": len(pairs),
        "groups_resampled": len(groups),
        "correct_a": round(sum(x for x, _ in pairs) / len(pairs), 4),
        "correct_b": round(sum(y for _, y in pairs) / len(pairs), 4),
        "right_in_a_only": only_a,
        "right_in_b_only": only_b,
        "discordant_share": round((only_a + only_b) / len(pairs), 4),
        "difference_b_minus_a": round((only_b - only_a) / len(pairs), 4),
        "difference_95_interval": [round(low, 4), round(high, 4)],
        "mcnemar_exact_p": round(mcnemar_exact(only_a, only_b), 4),
        "actions_a": dict(Counter(f"{a[i]['expected']}>{a[i]['action']}" for i in shared)),
        "actions_b": dict(Counter(f"{b[i]['expected']}>{b[i]['action']}" for i in shared)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("a", type=data_path)
    parser.add_argument("b", type=data_path)
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    result = compare(load(args.a), load(args.b), question_keys(args.questions))
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
