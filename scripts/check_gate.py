"""Fail when a run is worse than a reference run by more than an allowed margin.

Both arguments are `summary.json` files written by `chihozhwagroup.baseline`. The gate
is on the run as a whole: the share correct, the share with the right action, the
median time to first token, and the count of replies that could not be read. It exits
with status 1 and names each measure that failed.

    uv run python scripts/check_gate.py REFERENCE/summary.json RUN/summary.json

A drop inside the margin is not shown to be noise by this script. For that, compare the
two runs question by question with `scripts/compare_runs.py`.
"""

import argparse
import json
import sys

from chihozhwagroup.config import data_path


def failures(reference: dict, run: dict, points: float, slower: float) -> list[str]:
    was, now = reference["all"], run["all"]
    found = []
    if was["questions"] != now["questions"]:
        found.append(f"questions: {now['questions']} against {was['questions']}, not comparable")
    for measure in ("correct", "right_action"):
        drop = 100 * (was[measure] - now[measure])
        if drop > points:
            found.append(
                f"{measure}: {now[measure]:.1%} against {was[measure]:.1%}, "
                f"down {drop:.1f} points (allowed {points})"
            )
    if now["median_first_token_s"] > was["median_first_token_s"] * (1 + slower):
        found.append(
            f"median_first_token_s: {now['median_first_token_s']} against "
            f"{was['median_first_token_s']} (allowed {slower:.0%} slower)"
        )
    if now["failures"] > was["failures"]:
        found.append(f"failures: {now['failures']} against {was['failures']}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("reference", type=data_path)
    parser.add_argument("run", type=data_path)
    parser.add_argument("--points", type=float, default=3.0, help="allowed drop, in points")
    parser.add_argument("--slower", type=float, default=0.25, help="allowed slow-down, as a share")
    args = parser.parse_args()
    found = failures(
        json.loads(args.reference.read_text(encoding="utf-8")),
        json.loads(args.run.read_text(encoding="utf-8")),
        args.points,
        args.slower,
    )
    for line in found:
        print("FAIL", line)
    if found:
        sys.exit(1)
    print("pass")


if __name__ == "__main__":
    main()
