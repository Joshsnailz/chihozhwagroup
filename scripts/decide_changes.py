"""Decide which of the planned changes are accepted, from their comparisons.

Each change is compared with the baseline once, on the full development set, with
`compare_runs.py BASELINE CHANGE --out data/runs/compare-NAME.json`. This script takes
those files, each by name, and applies the rule:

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

    uv run python scripts/decide_changes.py data/runs/compare-strict-development.json data/runs/compare-reranked-development.json --out data/runs/decide-changes.json

The comparisons are given by name because the folder they are written to keeps the
earlier ones: a comparison is written again each time the runs are scored again, and the
old files stay beside the new. A folder may be given in place of names only where every
`compare-*.json` in it is to be decided. Nothing is picked out of a folder: if one of its
files lacks what the rule needs, or holds scores from another commit than this
checkout's, nothing is decided, and the message names each such file with the reason and
lists the files that could be given by name.

The output starts with a record of what the decision was made from (`record`): the level
of 5%, the number of planned changes, each comparison file with its hash and the commit
its scores are from, the commit of this checkout, the versions of what worked it out,
and each step of Holm's correction with the level it tests at. Holm takes the p-values
from the smallest up. The first is tested at 5% over the number planned, the next at 5%
over one fewer, and so on, and once one is above its level no later one passes. A
planned change with no comparison takes one of the last steps. Changes with the same
p-value take their steps in the order they were given in, and either order passes the
same changes. A change is accepted when its step is passed and it is an improvement.

`--out` writes the same text to a file, and does not write over one that is there.
"""

import argparse
import importlib.metadata
import json
import platform
import shlex
from pathlib import Path

from statsmodels.stats.multitest import multipletests

from chihozhwagroup.config import data_path
from chihozhwagroup.provenance import commit, file_hash

ALPHA = 0.05
PLANNED = 6
RECORDED = ("models", "inputs", "settings")
# As `compare_runs.py` writes it when the runs' own scores were compared.
OWN_SCORES = "each run's own scores"
NEEDED = ("runs", "run_records", "covers", "questions", "grouped_sign_flip_p")
# The name of the record in the output. A change is named by its run folder, so a run
# folder of this name could not be told from it.
RECORD = "record"


def scored_from(comparison: dict) -> set[tuple]:
    """The commits a comparison's scores are from. One, where one rule gave every score."""
    keys = comparison.get("answer_keys", {})
    if keys.get("scored_with", OWN_SCORES) != OWN_SCORES:
        return {(keys.get("scored_at_commit"),)}
    runs = [comparison["run_records"][side] or {} for side in ("a", "b")]
    return {tuple(run.get("rescored_at", [])[-1:] or run.get("commits", [])) for run in runs}


def at_a_commit(at: str | None) -> str:
    """The commit of the checkout deciding, where it is one with no changes in it."""
    if not at or at.endswith("-changed"):
        raise SystemExit(
            "This checkout is not at a commit with no changes in it, so the rule the "
            "scores have to be from is not known."
        )
    return at


def decide(comparisons: list[dict], planned: int, at: str | None) -> dict[str, dict]:
    """The decision on each comparison. `at` is the commit of the checkout deciding."""
    if not comparisons:
        raise SystemExit("No comparison was given, so there is nothing to decide.")
    at = at_a_commit(at)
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
    # inputs may be what the change is (a reranker's folder).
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
    rules = set().union(*map(scored_from, comparisons))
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


def holm_steps(decided: dict[str, dict], planned: int) -> list[dict]:
    """Each step of Holm's correction: the level it tests at, and what was tested there.

    The steps are in the order of the p-values, the smallest first, and changes with the
    same p-value keep the order they were given in. A planned change with no comparison
    counts as a p-value of 1, so it takes one of the last steps and has no name. Whether
    a step is passed is read from the adjusted p-value the decision itself rests on, so
    the two cannot disagree: it is at or below the level exactly when this step's
    p-value and every one before it were at or below their own.
    """
    tested: list[tuple[str | None, float, bool]] = [
        (name, made["grouped_sign_flip_p"], made["holm_adjusted_p"] <= ALPHA)
        for name, made in decided.items()
    ]
    tested += [(None, 1.0, False)] * (planned - len(decided))
    tested.sort(key=lambda step: step[1])
    return [
        {
            "step": position,
            "tested_at": ALPHA / (planned - position + 1),
            "change": name,
            "grouped_sign_flip_p": p,
            "passed": passed,
        }
        for position, (name, p, passed) in enumerate(tested, 1)
    ]


def record(files: list[Path], loaded: list[dict], decided: dict, planned: int, at: str) -> dict:
    """What the decision was made from, so that it can be made again and checked."""
    return {
        "alpha": ALPHA,
        "planned_changes": planned,
        "changes_compared": len(decided),
        "correction": "Holm, on the grouped sign-flip p-value",
        "decided_at_commit": at,
        "comparisons": [
            {
                "file": file.name,
                "sha256": file_hash(file),
                "change": comparison["runs"]["b"],
                # Read from the file. The decision stops unless it is this checkout's commit.
                "scores_from_commit": next(iter(scored_from(comparison)))[0],
            }
            for file, comparison in zip(files, loaded, strict=True)
        ],
        "holm_steps": holm_steps(decided, planned),
        "p_values": {
            "read_from": (
                "The comparison files, where `compare_runs.py` worked them out. The "
                "versions under `worked_out_with` are those the correction was made with."
            ),
            # The smallest p-value the grouped test can give, as each file states it.
            "smallest_grouped_p": sorted(
                {made["smallest_grouped_p"] for made in loaded if "smallest_grouped_p" in made}
            ),
            "read_with": (
                "A p-value equal to the smallest the grouped test can give is at the "
                "test's floor. It is written as below 0.0001, never as a number and "
                "never as zero."
            ),
        },
        "worked_out_with": {"python": platform.python_version()}
        | {name: importlib.metadata.version(name) for name in ("numpy", "statsmodels")},
    }


def files(given: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in given:
        inside = sorted(path.glob("compare-*.json")) if path.is_dir() else [path]
        if not inside:
            raise SystemExit(f"No compare-*.json file was found in {path}.")
        found += inside
    return found


def not_decided_here(file: Path, at: str) -> str | None:
    """Why a file found in a folder cannot be part of a decision at this commit, if it cannot."""
    try:
        comparison = json.loads(file.read_text(encoding="utf-8"))
    except json.JSONDecodeError, UnicodeDecodeError:
        return "it is not JSON"
    if not isinstance(comparison, dict):
        return "it is not a comparison"
    missing = [key for key in NEEDED if key not in comparison]
    if missing:
        return f"it lacks {', '.join(missing)}"
    try:
        rules = scored_from(comparison)
    except KeyError, AttributeError, TypeError:
        # Its run records are not the two a comparison holds.
        return "it is not a comparison"
    if rules == {(at,)}:
        return None
    named = sorted({str(mark) for rule in rules for mark in rule})
    if () in rules:
        named.append("a run whose record names no commit")
    return f"its scores are from {', '.join(named)}"


def whole_folders(given: list[Path], at: str) -> None:
    """Stop where a folder holds a comparison that cannot be decided at this commit.

    Leaving such a file out would make the changes decided on depend on what the folder
    happened to hold, and a planned change whose comparison was left out would pass for
    one not yet compared. So nothing is left out: each file is named with its reason,
    and the rest are listed to be given by name.
    """
    for folder in (path for path in given if path.is_dir()):
        inside = files([folder])
        reasons = {file: not_decided_here(file, at) for file in inside}
        if not any(reasons.values()):
            continue
        refused = "\n".join(f"  {file.name}: {why}" for file, why in reasons.items() if why)
        # Quoted for the command line: the path of the data folder may hold a space.
        fit = "\n".join(f"  {shlex.quote(str(file))}" for file, why in reasons.items() if not why)
        raise SystemExit(
            f"Nothing is decided from {folder}: {sum(1 for why in reasons.values() if why)} "
            f"of its {len(inside)} compare-*.json files cannot be decided at this checkout's "
            f"commit ({at}).\n{refused}\n"
            + (
                f"These hold what the rule needs and scores from this commit. Give the "
                f"ones to decide by name:\n{fit}"
                if fit
                else "None of its files holds scores from this commit."
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "comparisons",
        type=data_path,
        nargs="+",
        help="files written by compare_runs.py --out, or a folder that holds no others",
    )
    parser.add_argument("--planned", type=int, default=PLANNED)
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise SystemExit(f"{args.out} is already there, and is not written over.")
    found = files(args.comparisons)
    # Before any file is read: no file's scores are from a checkout with changes in it,
    # so that is what is said, and the files are not blamed for it.
    at = at_a_commit(commit())
    whole_folders(args.comparisons, at)
    loaded = [json.loads(file.read_text(encoding="utf-8")) for file in found]
    decided = decide(loaded, args.planned, at)
    if RECORD in decided:
        raise SystemExit(
            f"A change is named {RECORD}, which is the name of the record in the output."
        )
    result = {RECORD: record(found, loaded, decided, args.planned, at)} | decided
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
