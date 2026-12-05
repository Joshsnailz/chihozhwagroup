"""Decide which of the planned changes are accepted, from their comparisons.

Each change is compared with the baseline once, on the full development set, with
`compare_runs.py BASELINE CHANGE --out data/runs/compare-NAME.json`. This script takes
those files, or a folder of them, and applies the rule:

- The p-value is the grouped one (`grouped_sign_flip_p`), which resamples questions that
  share a key together. McNemar's test treats questions as independent, and they are not.
- Holm's correction across all the planned changes, so the chance of any false win
  stays at 5%. A planned change with no comparison yet counts as a p-value of 1, which
  keeps the correction as strict as if all had been run.
- The change must be an improvement.

It stops if a comparison is not on the whole development set and nothing else, if the
comparisons do not share one baseline (the same folder name, and the same models, inputs
and settings in its run record; the commits are not compared, since a resumed run gains
one), if a run has no record of what produced it, a record that does not cover all its
rows, or a record without its models, inputs or settings, if a change was run on other
question or wording files than the baseline, if a comparison's runs were scored again by
another question file than their own or by code that is not a commit (`compare_runs.py
--one-key`), if a run was made, or last scored again, from a checkout with changes in it,
if the scores compared are not all from the commit this script is run at (the scoring
rule changes between commits, so every run is scored again from the checkout the
decision is made in, with no changes in it, before any is compared), or if a change
appears twice.

The planned changes are the six that can raise the score on the generation questions:
dense retrieval, hybrid retrieval, reranking, chunking, thinking on, and the strict
hand-off prompt. Each is compared with the first baseline (keyword search, the baseline
prompt) on the share of answers correct by rule.

    uv run python scripts/decide_changes.py data/runs
"""

import argparse
import json
from pathlib import Path

from statsmodels.stats.multitest import multipletests

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit

ALPHA = 0.05
PLANNED = 6
RECORDED = ("models", "inputs", "settings")
# As `compare_runs.py` writes it when the runs' own scores were compared.
OWN_SCORES = "each run's own scores"
NEEDED = ("runs", "run_records", "covers", "questions", "grouped_sign_flip_p")


def decide(comparisons: list[dict], planned: int, at: str | None) -> dict[str, dict]:
    """The decision on each comparison. `at` is the commit of the checkout deciding."""
    if not comparisons:
        raise SystemExit("No comparison was given, so there is nothing to decide.")
    if not at or at.endswith("-changed"):
        raise SystemExit(
            "This checkout is not at a commit with no changes in it, so the rule the "
            "scores have to be from is not known."
        )
    for comparison in comparisons:
        missing = [key for key in NEEDED if key not in comparison]
        if missing:
            raise SystemExit(
                f"A comparison lacks {', '.join(missing)}. Write it again with the current "
                "compare_runs.py --out."
            )
    names = [comparison["runs"]["b"] for comparison in comparisons]
    if len(set(names)) != len(names):
        raise SystemExit("A change appears in more than one comparison. Each is tested once.")
    if len(comparisons) > planned:
        raise SystemExit(f"{len(comparisons)} comparisons, but only {planned} were planned.")
    baselines = {comparison["runs"]["a"] for comparison in comparisons}
    if len(baselines) > 1:
        raise SystemExit(f"The comparisons use different baselines: {sorted(baselines)}.")
    records = [comparison["run_records"] for comparison in comparisons]
    runs = [record[side] for record in records for side in ("a", "b")]
    if any(
        run is None or "not_recorded" in run or any(part not in run for part in RECORDED)
        for run in runs
    ):
        raise SystemExit(
            "A run has no run.json, or one that does not cover all its rows, or one "
            "without its models, inputs or settings, so what produced it is not known. "
            "Run it again in a new folder."
        )
    # The replies and the scores both have to be traceable to a commit: every commit
    # the run was made at, and the last rescore, which replaces the scores of the
    # earlier ones.
    for run in runs:
        marks = [*run.get("commits", []), *run.get("rescored_at", [])[-1:]]
        if not run.get("commits") or any(not m or str(m).endswith("-changed") for m in marks):
            raise SystemExit(
                "A run was made, or last scored, by code that is not a commit. A run made "
                "so is run again; one scored so is rescored from a checkout with no "
                "changes in it."
            )
    # The commits are left out: a run folder gains one each time it is resumed.
    if any(record["a"][part] != records[0]["a"][part] for record in records for part in RECORDED):
        raise SystemExit("The baseline's models, inputs or settings differ between comparisons.")
    # A change is run on the baseline's questions in the baseline's wording. The other
    # inputs may be what the change is (a rebuilt knowledge base for chunking).
    for name, record in zip(names, records, strict=True):
        asked = [
            {
                key: value
                for key, value in record[side]["inputs"].items()
                if key == "questions" or key.startswith("wording")
            }
            for side in ("a", "b")
        ]
        if asked[0] != asked[1]:
            raise SystemExit(f"{name} compares runs made from different question or wording files.")
    # A comparison whose runs were scored again by one question file is decided only when
    # that file is the one the runs were made from. One made before this was recorded
    # compared the runs' own scores.
    for name, comparison in zip(names, comparisons, strict=True):
        scored_with = comparison.get("answer_keys", {}).get("scored_with", OWN_SCORES)
        made_from = comparison["run_records"]["a"]["inputs"].get("questions")
        if scored_with not in (OWN_SCORES, made_from):
            raise SystemExit(f"{name} was scored by another question file than its runs'.")
        scored_at = comparison.get("answer_keys", {}).get("scored_at_commit")
        if scored_with != OWN_SCORES and (not scored_at or scored_at.endswith("-changed")):
            raise SystemExit(f"{name} was scored again by code that is not a commit.")
    # One scoring rule for everything that is decided, and it is this checkout's: the
    # rule changes between commits, and the same replies scored at two commits differ by
    # more than a change may add. One shared commit is not enough, since comparisons
    # scored wholly by an earlier rule share one too.
    rules = set()
    for comparison in comparisons:
        keys = comparison.get("answer_keys", {})
        if keys.get("scored_with", OWN_SCORES) != OWN_SCORES:
            rules.add((keys["scored_at_commit"],))
            continue
        for side in ("a", "b"):
            run = comparison["run_records"][side]
            rules.add(tuple(run.get("rescored_at", [])[-1:] or run["commits"]))
    if rules != {(at,)}:
        raise SystemExit(
            f"The scores compared are from {sorted(map(list, rules))}, and this checkout "
            f"is at {at}. Score every run again from this checkout (baseline --rescore), "
            "then compare them again."
        )
    for name, comparison in zip(names, comparisons, strict=True):
        covers = comparison["covers"]
        if covers["development_questions"] != covers["of"] or covers["other_questions"]:
            raise SystemExit(
                f"{name} covers {covers['development_questions']} of {covers['of']} development "
                f"questions and {covers['other_questions']} others. The rule is decided on the "
                "whole development set and nothing else."
            )
    p_values = [comparison["grouped_sign_flip_p"] for comparison in comparisons]
    padded = p_values + [1.0] * (planned - len(names))
    adjusted = multipletests(padded, alpha=ALPHA, method="holm")[1]
    decided = {}
    for name, comparison, p_adjusted in zip(names, comparisons, adjusted, strict=False):
        decided[name] = {
            "baseline": comparison["runs"]["a"],
            # The one commit whose scoring rule every score decided on is from.
            "scored_at_commit": at,
            "questions_scored_in_both": comparison["questions"],
            "difference_b_minus_a": comparison["difference_b_minus_a"],
            "difference_95_interval": comparison["difference_95_interval"],
            "grouped_sign_flip_p": comparison["grouped_sign_flip_p"],
            "holm_adjusted_p": float(p_adjusted),
            "accepted": bool(p_adjusted <= ALPHA and comparison["difference_b_minus_a"] > 0),
        }
    return decided


def files(given: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in given:
        inside = sorted(path.glob("compare-*.json")) if path.is_dir() else [path]
        if not inside:
            raise SystemExit(f"No compare-*.json file was found in {path}.")
        found += inside
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("comparisons", type=data_path, nargs="+", help="files, or a folder")
    parser.add_argument("--planned", type=int, default=PLANNED)
    args = parser.parse_args()
    loaded = [json.loads(file.read_text(encoding="utf-8")) for file in files(args.comparisons)]
    print(json.dumps(decide(loaded, args.planned, commit()), indent=2))


if __name__ == "__main__":
    main()
