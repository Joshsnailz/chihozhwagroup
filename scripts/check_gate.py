"""Fail when a run is worse than a reference run by more than an allowed margin.

Both arguments are `summary.json` files of answering runs, written by
`chihozhwagroup.baseline` or by `chihozhwagroup.answering`. The gate is on the run as a
whole: the share correct, the share with the right action, the median wait, and the
count of replies that could not be read. It exits with status 1 and names each measure
that failed.

    uv run python scripts/check_gate.py REFERENCE/summary.json RUN/summary.json

The wait is compared only between two runs of one kind. A baseline run makes one chat
request a question, and its time to first token is from that request, after its search.
A run of the support app's agent makes several, and its wait is from the question to the
first word of the reply, with its searches and the model's earlier steps in it. The two
are not one measure, so between a run of each the timing is not compared, and the gate
says so; correctness and failures are compared all the same.

A drop inside the margin is not shown to be noise by this script. For that, compare the
two runs question by question with `scripts/compare_runs.py`.
"""

import argparse
import json
import sys

from chihozhwagroup.config import data_path

# Each kind of answering run, with the measure of its summary the wait is compared by.
TIMED_BY = {
    "the one-request baseline": "median_first_token_s",
    "the support app's agent": "median_wait_for_reply_s",
}


def kind_of(summary: dict) -> str:
    """Which kind of answering run a summary is of. A baseline summary does not say."""
    agent = summary.get("kind_of_run") == "agent"
    return "the support app's agent" if agent else "the one-request baseline"


def timing_not_compared(reference: dict, run: dict) -> str | None:
    """Why the two summaries' timing is not compared, or None when it is."""
    was, now = kind_of(reference), kind_of(run)
    if was != now:
        return (
            f"timing: the reference is a run of {was} and the run is a run of {now}. The "
            f"first is timed by {TIMED_BY[was]} and the second by {TIMED_BY[now]}, which "
            "are not the same measure, so the timing is not compared."
        )
    measure = TIMED_BY[now]
    if reference["all"].get(measure) is None or run["all"].get(measure) is None:
        return f"timing: {measure} is not in both summaries, so the timing is not compared."
    return None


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
    if timing_not_compared(reference, run) is None:
        timed = TIMED_BY[kind_of(run)]
        if now[timed] > was[timed] * (1 + slower):
            found.append(
                f"{timed}: {now[timed]} against {was[timed]} (allowed {slower:.0%} slower)"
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
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    run = json.loads(args.run.read_text(encoding="utf-8"))
    left_out = timing_not_compared(reference, run)
    if left_out:
        print("NOT COMPARED", left_out)
    found = failures(reference, run, args.points, args.slower)
    for line in found:
        print("FAIL", line)
    if found:
        sys.exit(1)
    print("pass, with the timing not compared" if left_out else "pass")


if __name__ == "__main__":
    main()
