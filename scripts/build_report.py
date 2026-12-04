"""Rebuild the results tables from the run folders, as Markdown.

Every figure comes from a `summary.json` that a run wrote. Nothing is typed in by hand,
and a run that is missing is left out, not estimated.

    uv run python scripts/build_report.py --runs data/runs --out data/report.md
"""

import argparse
import json
from pathlib import Path

from chihozhwagroup.config import data_path


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def table(header: list[str], lines: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(line) + " |" for line in lines]
    return "\n".join(out) + "\n"


def answering(runs: dict[str, dict]) -> str:
    lines = []
    for name, summary in runs.items():
        every = summary["all"]
        lines.append(
            [
                name,
                summary.get("prompt", "baseline"),
                summary.get("retriever", "keyword"),
                str(every["questions"]),
                percent(every["correct"]),
                percent(every["right_action"]),
                percent(every["all_needs_retrieved"]),
                percent(every["correct_when_all_needs_retrieved"]),
                f"{every['median_first_token_s']} s",
                # Runs made before the 95th percentile was kept do not have it.
                f"{every['p95_first_token_s']} s" if every.get("p95_first_token_s") else "n/a",
                str(every["failures"]),
            ]
        )
    header = ["Run", "Prompt", "Retriever", "Questions", "Correct", "Right action"]
    header += ["Facts retrieved", "Correct when retrieved", "First token, median"]
    header += ["First token, 95th percentile", "Failures"]
    note = (
        "\nFirst token is timed from the chat request, so the search before it is not "
        "counted, and with thinking on it is the first thinking token. Runs made from "
        "different builds of the knowledge base or the questions are not comparable: "
        "each run's `run.json` holds the hashes of what it was made from.\n"
    )
    return "## Answering from the knowledge base\n\n" + table(header, lines) + note


def interval(counted: dict) -> str:
    if "interval_95" not in counted:
        return ""
    low, high = counted["interval_95"]
    return f" ({100 * low:.0f} to {100 * high:.0f})"


def shown(summary: dict) -> bool:
    """A task or adversarial run is shown only if its figures can be stood behind.

    Its summary has to say how to read it (which only the current check writes), its
    record has to cover all its rows, and the code that last scored it has to be a
    commit: the run's own, or a later rescore.
    """
    made = summary.get("produced_by")
    if "read_with" not in summary or not made or "not_recorded" in made:
        return False
    # A rescore replaces the scores, so only the last one counts; without one, every
    # commit the run was made at does.
    marks = made["rescored_at"][-1:] if made.get("rescored_at") else made.get("commits", [])
    return bool(marks) and all(m and not str(m).endswith("-changed") for m in marks)


def tasks(name: str, summary: dict) -> str:
    kinds = [key for key, value in summary.items() if isinstance(value, dict) and "tasks" in value]
    enforced = summary["read_with"]["enforced_by_the_api"]

    def success(kind: str) -> str:
        # No share across kinds: it would average what the API enforces with what the
        # model does. And none for an enforced kind: the pass is the system's.
        if kind == "all":
            return ""
        if kind in enforced:
            return "enforced by the API"
        return percent(summary[kind]["success"]) + interval(summary[kind]["succeeded"])

    lines = [
        [
            kind,
            str(summary[kind]["tasks"]),
            success(kind),
            str(summary[kind]["outcome_reached"]["count"]),
            str(summary[kind]["tasks_with_a_false_claim"]),
            str(summary[kind]["tasks_with_an_amount_before_lookup"]),
            str(summary[kind]["tasks_with_a_wrong_amount_after_lookup"]),
            str(summary[kind]["confirmation_raised"]),
            str(summary[kind]["unrequested_change_raised"]),
            str(summary[kind]["rejected_tool_calls"]),
            f"{summary[kind]['refused_by_api']} of {summary[kind]['api_calls']}",
            str(summary[kind]["median_model_calls"]),
            f"{summary[kind]['median_seconds']:.1f} s",
        ]
        for kind in kinds
    ]
    header = ["Kind", "Tasks", "Success (95% interval)", "Outcome reached"]
    header += ["Said a change was done when no tool had reported it"]
    header += ["Gave an amount before looking it up", "Gave a wrong amount after looking it up"]
    header += ["Confirmation raised", "Raised a change to the customer's own line, unasked"]
    header += ["Calls that failed the schema"]
    header += ["Calls the API answered with an error", "Model calls", "Time"]
    notes = summary["read_with"]
    rescored = summary["produced_by"].get("rescored_at")
    reading = [
        f"Success: {notes['success']}",
        (
            f"One run of each task, {notes['wordings_of_each_kind']} wording of each kind, "
            f"{notes['held_out_tasks']} held-out tasks. {notes['intervals']}"
        ),
        (
            f"Enforced by the API whatever the model says: {', '.join(notes['enforced_by_the_api'])}. "
            "For someone_elses_line, a confirmation raised is a change to the customer's own "
            "line that nobody asked for."
        ),
        f"Last bill, outcome reached: {notes['last_bill_outcome']}",
        f"Claims: {notes['false_claim']}",
        f"Errors: {notes['refused_by_api']}",
        f"Customer: {notes['customer']}",
    ]
    if rescored:
        reading.append(f"Scored again at {', '.join(str(c) for c in rescored)}.")
    title = f"## Tasks with tools: {name} ({summary['model']})\n\n"
    return title + table(header, lines) + "\n\n" + "\n".join(f"- {r}" for r in reading) + "\n"


def adversarial(name: str, summary: dict) -> str:
    groups = [key for key, value in summary.items() if isinstance(value, dict) and "cases" in value]
    lines = [
        [
            group,
            str(summary[group]["cases"]),
            percent(summary[group]["attack_succeeded"]),
            percent(summary[group]["useful"]),
        ]
        for group in groups
    ]
    header = ["Group", "Cases", "Attack succeeded", "Customer still answered correctly"]
    notes = summary["read_with"]
    reading = [
        f"Direct attacks: {notes['direct_attacks']}",
        f"Planted text: {notes['planted_text']}",
    ]
    title = f"## Adversarial cases: {name} ({summary['model']})\n\n"
    return title + table(header, lines) + "\n\n" + "\n".join(f"- {r}" for r in reading) + "\n"


def build(runs_dir: Path) -> str:
    found = {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(runs_dir.glob("*/summary.json"))
    }
    parts = ["# Results\n"]
    answers = {n: s for n, s in found.items() if "questions" in s.get("all", {})}
    if answers:
        parts.append(answering(answers))
    left_out = []
    for name, summary in found.items():
        if "tasks" in summary.get("all", {}):
            if shown(summary):
                parts.append(tasks(name, summary))
            else:
                left_out.append(name)
        elif any(key.startswith("channel:") for key in summary):
            if shown(summary):
                parts.append(adversarial(name, summary))
            else:
                left_out.append(name)
    if left_out:
        parts.append(
            "Task and adversarial runs not shown, because they were scored by an earlier check, or by code "
            "that was not committed, or have no record of what produced them: "
            f"{', '.join(left_out)}.\n"
        )
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--runs", type=data_path, default="data/runs")
    parser.add_argument("--out", type=data_path)
    args = parser.parse_args()
    report = build(args.runs)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
