"""Sample sizes for paired comparisons, and what each tier of the question set can detect.

Prints every figure the power calculation uses, so none is typed by hand:

- questions needed to detect a change, by the normal approximation to McNemar's test
  (5% two-sided, 80% power), for a range of discordance
- the smallest change each tier detects at each discordance, and the power the exact
  McNemar test (the one `compare_runs.py` runs) has at that change
- the margin on a single score, and the size an unpaired comparison would need
- how many distinct questions each tier really holds, because the calculation treats
  questions as independent and repeated ones are not
- with `--pair A B`, the discordance measured between two runs, and with `--run`, the
  measured seconds per question

    uv run python scripts/power_calculation.py --pair data/runs/baseline-smoke-reworded data/runs/strict-smoke-reworded --run data/runs/baseline-smoke-reworded
"""

import argparse
import json
import math
from pathlib import Path

from scipy.stats import binom, norm

from chihozhwagroup.config import data_path

ALPHA, POWER = 0.05, 0.80
Z_ALPHA, Z_POWER = norm.ppf(1 - ALPHA / 2), norm.ppf(POWER)
TIERS = {"smoke": 300, "nightly": 1400, "development": 3500, "held_out": 1500}


def needed(discordance: float, change: float) -> int:
    """Questions needed to detect `change` (a proportion) at this discordance."""
    top = Z_ALPHA * math.sqrt(discordance) + Z_POWER * math.sqrt(discordance - change**2)
    return math.ceil(top**2 / change**2)


def detectable(discordance: float, questions: int) -> float:
    """The smallest change the approximation says `questions` can detect."""
    low, high = 0.0, math.sqrt(discordance)
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if needed(discordance, middle) > questions else (low, middle)
    return high


def exact_power(discordance: float, change: float, questions: int) -> float:
    """Power of the two-sided exact McNemar test for this change."""
    gain = (discordance + change) / (2 * discordance)  # share of discordant pairs won
    spread = 6 * math.sqrt(questions * discordance * (1 - discordance))
    centre = questions * discordance
    total = 0.0
    for pairs in range(max(1, int(centre - spread)), min(questions, int(centre + spread)) + 1):
        # The largest lower tail still inside the rejection region for this many pairs.
        cut = int(binom.ppf(ALPHA / 2, pairs, 0.5))
        while cut >= 0 and binom.cdf(cut, pairs, 0.5) > ALPHA / 2:
            cut -= 1
        rejected = (
            binom.cdf(cut, pairs, gain) + binom.sf(pairs - cut - 1, pairs, gain)
            if cut >= 0
            else 0.0
        )
        total += binom.pmf(pairs, questions, discordance) * rejected
    return total


def unpaired(score: float, change: float) -> int:
    """Questions per configuration for an unpaired comparison of two proportions."""
    other = score + change
    pooled = (score + other) / 2
    top = Z_ALPHA * math.sqrt(2 * pooled * (1 - pooled)) + Z_POWER * math.sqrt(
        score * (1 - score) + other * (1 - other)
    )
    return math.ceil(top**2 / change**2)


def margin(score: float, questions: int) -> float:
    return Z_ALPHA * math.sqrt(score * (1 - score) / questions)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def measured_discordance(a: Path, b: Path) -> dict:
    first = {row["id"]: row["correct"] for row in rows(a / "results.jsonl")}
    second = {row["id"]: row["correct"] for row in rows(b / "results.jsonl")}
    both = [i for i in first if first[i] is not None and second.get(i) is not None]
    differ = sum(1 for i in both if bool(first[i]) != bool(second[i]))
    return {"a": a.name, "b": b.name, "questions": len(both), "discordance": differ / len(both)}


def distinct(questions: Path) -> dict:
    every = rows(questions)

    def one(group: list[dict]) -> dict:
        return {
            "questions": len(group),
            "distinct_keys": len({q["key"] for q in group}),
            "distinct_plain_wordings": len({q["plain"] for q in group}),
        }

    return {
        "smoke": one([q for q in every if "smoke" in q["subsets"]]),
        "nightly": one([q for q in every if "nightly" in q["subsets"]]),
        "development": one([q for q in every if q["split"] == "development"]),
        "held_out": one([q for q in every if q["split"] == "held_out"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--pair", type=data_path, nargs=2, action="append", default=[])
    parser.add_argument("--run", type=data_path, action="append", default=[])
    parser.add_argument("--questions", type=data_path, default="data/questions/generation.jsonl")
    parser.add_argument("--scores", type=float, nargs="+", default=[0.8, 0.68, 0.5])
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    pairs = [measured_discordance(a, b) for a, b in args.pair]
    levels = {"assumed 10%": 0.10, "assumed 15%": 0.15, "assumed 20%": 0.20, "assumed 30%": 0.30}
    levels |= {f"measured, {p['a']} against {p['b']}": p["discordance"] for p in pairs}
    seconds = {}
    for run in args.run:
        times = [row["total_s"] for row in rows(run / "results.jsonl") if row.get("total_s")]
        seconds[run.name] = sum(times) / len(times)
    result = {
        "z_values": {"alpha": Z_ALPHA, "power": Z_POWER},
        "questions_needed": {
            name: {f"{points} points": needed(d, points / 100) for points in (2, 3, 5)}
            for name, d in levels.items()
        },
        "unpaired_at_80_percent_for_2_points": unpaired(0.80, 0.02),
        "measured_discordance": pairs,
        "tiers": {
            tier: {
                name: {
                    "detectable_points": round(100 * detectable(d, n), 2),
                    "exact_test_power_there": round(exact_power(d, detectable(d, n), n), 3),
                }
                for name, d in levels.items()
            }
            for tier, n in TIERS.items()
        },
        "margin_on_one_score_points": {
            tier: {f"at {score:.0%}": round(100 * margin(score, n), 2) for score in args.scores}
            for tier, n in TIERS.items()
        },
        "seconds_per_question": {name: round(value, 2) for name, value in seconds.items()},
        "hours_per_tier": {
            name: {tier: round(n * value / 3600, 2) for tier, n in TIERS.items()}
            for name, value in seconds.items()
        },
        "distinct_questions": distinct(args.questions),
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
