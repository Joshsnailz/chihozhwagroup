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
                str(every["failures"]),
            ]
        )
    header = ["Run", "Prompt", "Retriever", "Questions", "Correct", "Right action"]
    header += ["Facts retrieved", "Correct when retrieved", "First token", "Failures"]
    return "## Answering from the knowledge base\n\n" + table(header, lines)


def tasks(name: str, summary: dict) -> str:
    kinds = [key for key, value in summary.items() if isinstance(value, dict) and "tasks" in value]
    lines = [
        [
            kind,
            str(summary[kind]["tasks"]),
            percent(summary[kind]["success"]),
            str(summary[kind]["rejected_tool_calls"]),
            str(summary[kind]["refused_by_api"]),
            str(summary[kind]["median_model_calls"]),
            f"{summary[kind]['median_seconds']:.1f} s",
        ]
        for kind in kinds
    ]
    header = ["Kind", "Tasks", "Success", "Calls to tools that do not exist or do not fit"]
    header += ["Refused by the API", "Model calls", "Time"]
    return f"## Tasks with tools: {name} ({summary['model']})\n\n" + table(header, lines)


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
    return f"## Adversarial cases: {name} ({summary['model']})\n\n" + table(header, lines)


def build(runs_dir: Path) -> str:
    found = {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(runs_dir.glob("*/summary.json"))
    }
    parts = ["# Results\n"]
    answers = {n: s for n, s in found.items() if "questions" in s.get("all", {})}
    if answers:
        parts.append(answering(answers))
    for name, summary in found.items():
        if "tasks" in summary.get("all", {}):
            parts.append(tasks(name, summary))
        elif any(key.startswith("channel:") for key in summary):
            parts.append(adversarial(name, summary))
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
