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
- what the acceptance rule costs: each of `--changes` planned changes is tested once on
  the full development set, with a Holm correction, so the first test is at 5% divided
  by the number of changes
- the worst case for repeated questions: if every question that shares a key moved
  together, the real sample would shrink by the design effect printed here

    uv run python scripts/power_calculation.py --pair data/runs/baseline-smoke-reworded data/runs/strict-smoke-reworded --run data/runs/baseline-smoke-reworded
"""

import argparse
import json
import math
from pathlib import Path

from scipy.stats import binom, norm
from statsmodels.stats.proportion import proportion_confint

from chihozhwagroup.config import data_path

ALPHA, POWER = 0.05, 0.80
Z_ALPHA, Z_POWER = float(norm.ppf(1 - ALPHA / 2)), float(norm.ppf(POWER))
TIERS = {"smoke": 300, "nightly": 1400, "development": 3500, "held_out": 1500}


def needed(discordance: float, change: float, alpha: float = ALPHA) -> int:
    """Questions needed to detect `change` (a proportion) at this discordance."""
    z_alpha = float(norm.ppf(1 - alpha / 2))
    top = z_alpha * math.sqrt(discordance) + Z_POWER * math.sqrt(discordance - change**2)
    return math.ceil(top**2 / change**2)


def detectable(discordance: float, questions: float, alpha: float = ALPHA) -> float:
    """The smallest change the approximation says `questions` can detect."""
    low, high = 0.0, math.sqrt(discordance)
    for _ in range(60):
        middle = (low + high) / 2
        fits = needed(discordance, middle, alpha) <= questions
        low, high = (low, middle) if fits else (middle, high)
    return high


def exact_power(discordance: float, change: float, questions: int, alpha: float = ALPHA) -> float:
    """Power of the two-sided exact McNemar test for this change."""
    gain = (discordance + change) / (2 * discordance)  # share of discordant pairs won
    spread = 6 * math.sqrt(questions * discordance * (1 - discordance))
    centre = questions * discordance
    total = 0.0
    for pairs in range(max(1, int(centre - spread)), min(questions, int(centre + spread)) + 1):
        # The largest lower tail still inside the rejection region for this many pairs.
        cut = int(binom.ppf(alpha / 2, pairs, 0.5))
        while cut >= 0 and binom.cdf(cut, pairs, 0.5) > alpha / 2:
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
    low, high = proportion_confint(differ, len(both), alpha=ALPHA, method="wilson")
    return {
        "a": a.name,
        "b": b.name,
        "questions": len(both),
        "discordance": differ / len(both),
        "discordance_95_interval": [round(low, 4), round(high, 4)],
    }


def goal_met_below(questions: int, change: float, alpha: float = ALPHA) -> float:
    """The discordance below which `questions` detect `change`."""
    low, high = change**2 + 1e-9, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if needed(middle, change, alpha) <= questions else (low, middle)
    return low


def distinct(questions: Path) -> dict:
    every = rows(questions)

    def one(group: list[dict]) -> dict:
        sizes: dict[str, int] = {}
        for q in group:
            sizes[q["key"]] = sizes.get(q["key"], 0) + 1
        return {
            "questions": len(group),
            "distinct_keys": len(sizes),
            "distinct_plain_wordings": len({q["plain"] for q in group}),
            "largest_group": max(sizes.values()),
            # If questions that share a key always moved together.
            "worst_case_design_effect": round(sum(n * n for n in sizes.values()) / len(group), 2),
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
    parser.add_argument("--changes", type=int, default=8, help="planned changes to test")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    pairs = [measured_discordance(a, b) for a, b in args.pair]
    levels = {"assumed 10%": 0.10, "assumed 15%": 0.15, "assumed 20%": 0.20, "assumed 30%": 0.30}
    levels |= {f"measured, {p['a']} against {p['b']}": p["discordance"] for p in pairs}
    seconds = {}
    for run in args.run:
        times = [row["total_s"] for row in rows(run / "results.jsonl") if row.get("total_s")]
        seconds[run.name] = sum(times) / len(times)
    groups = distinct(args.questions)
    development = TIERS["development"]
    strictest = ALPHA / args.changes
    result = {
        "z_values": {"alpha": Z_ALPHA, "power": Z_POWER},
        "questions_needed": {
            name: {f"{points} points": needed(d, points / 100) for points in (2, 3, 5)}
            for name, d in levels.items()
        },
        "exact_test_power_at_questions_needed": {
            name: {
                f"{points} points": round(exact_power(d, points / 100, needed(d, points / 100)), 3)
                for points in (2, 3, 5)
            }
            for name, d in levels.items()
        },
        "unpaired_at_80_percent_for_2_points": unpaired(0.80, 0.02),
        "development_detects_2_points_below_discordance": round(
            goal_met_below(development, 0.02), 4
        ),
        "smoke_at_the_scored_count": [
            {
                "pair": f"{p['a']} against {p['b']}",
                "questions": p["questions"],
                "detectable_points": round(100 * detectable(p["discordance"], p["questions"]), 2),
                "detectable_points_at_20_percent": round(100 * detectable(0.20, p["questions"]), 2),
            }
            for p in pairs
        ],
        "acceptance_rule": {
            "planned_changes": args.changes,
            "any_significant_result_with_no_correction": round(1 - (1 - ALPHA) ** args.changes, 3),
            "any_false_win_with_no_correction": round(1 - (1 - ALPHA / 2) ** args.changes, 3),
            "holm_first_test_level": strictest,
            "development_detects_2_points_at_the_first_test_level_below_discordance": round(
                goal_met_below(development, 0.02, strictest), 4
            ),
            "generation_hours_for_all_changes": {
                name: round(args.changes * development * value / 3600, 1)
                for name, value in seconds.items()
            },
            # Holm's first step is the strictest, so these are the worst case for a change:
            # later steps test at a looser level once an earlier change has passed.
            "development_set_at_the_first_test_level": {
                name: {
                    "detectable_points": round(100 * detectable(d, development, strictest), 2),
                    "exact_test_power_there": round(
                        exact_power(
                            d, detectable(d, development, strictest), development, strictest
                        ),
                        3,
                    ),
                    "exact_test_power_for_the_uncorrected_detectable_change": round(
                        exact_power(d, detectable(d, development), development, strictest), 3
                    ),
                }
                for name, d in levels.items()
            },
        },
        "worst_case_for_repeated_questions": {
            tier: {
                "design_effect": groups[tier]["worst_case_design_effect"],
                "detectable_points": {
                    name: round(
                        100 * detectable(d, n / groups[tier]["worst_case_design_effect"]), 2
                    )
                    for name, d in levels.items()
                },
                "margin_on_one_score_points": {
                    f"at {score:.0%}": round(
                        100
                        * margin(score, n)
                        * math.sqrt(groups[tier]["worst_case_design_effect"]),
                        2,
                    )
                    for score in args.scores
                },
            }
            for tier, n in TIERS.items()
        },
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
        "distinct_questions": groups,
    }
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
