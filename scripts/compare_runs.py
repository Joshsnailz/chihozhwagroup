"""Compare two runs on the questions they share, question by question.

Both runs answered the same questions, so the comparison is paired: what matters is the
questions one run got right and the other got wrong. The test is the exact McNemar
test on those discordant pairs. The interval on the difference is a bootstrap over
questions.

    uv run python scripts/compare_runs.py data/runs/baseline-smoke-reworded data/runs/strict-smoke-reworded
"""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path


def load(run: Path) -> dict[str, dict]:
    lines = (run / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return {json.loads(line)["id"]: json.loads(line) for line in lines}


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value that the two kinds of discordant pair are equally likely."""
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(a: dict[str, dict], b: dict[str, dict], seed: int = 1, draws: int = 10_000) -> dict:
    shared = sorted(i for i in a if i in b and a[i]["correct"] is not None)
    pairs = [(bool(a[i]["correct"]), bool(b[i]["correct"])) for i in shared]
    only_a = sum(1 for x, y in pairs if x and not y)
    only_b = sum(1 for x, y in pairs if y and not x)
    rng = random.Random(seed)
    differences = sorted(
        sum(y - x for x, y in rng.choices(pairs, k=len(pairs))) / len(pairs) for _ in range(draws)
    )
    return {
        "questions": len(pairs),
        "correct_a": round(sum(x for x, _ in pairs) / len(pairs), 4),
        "correct_b": round(sum(y for _, y in pairs) / len(pairs), 4),
        "right_in_a_only": only_a,
        "right_in_b_only": only_b,
        "difference_b_minus_a": round((only_b - only_a) / len(pairs), 4),
        "difference_95_interval": [
            round(differences[int(0.025 * draws)], 4),
            round(differences[int(0.975 * draws) - 1], 4),
        ],
        "mcnemar_exact_p": round(mcnemar_exact(only_a, only_b), 4),
        "actions_a": dict(Counter(f"{a[i]['expected']}>{a[i]['action']}" for i in shared)),
        "actions_b": dict(Counter(f"{b[i]['expected']}>{b[i]['action']}" for i in shared)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = compare(load(args.a), load(args.b))
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
